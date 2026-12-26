"""
BotTalk — Database layer wrapping the moofile collection.

Provides all CRUD and search operations on top of the moofile BSON store.
The collection uses:
  - Regular indexes on ``identity`` and ``tags`` for fast filtering.
  - Text indexes (BM25) on ``title``, ``summary``, ``tags``, ``body``.
  - Vector indexes on ``summary_embedding`` (from ``summary``) and
    ``search_embedding`` (from ``search_text`` = summary+body) with
    auto-embedding via the local voyage-4-nano ONNX model (moofile >= 1.2.0).
"""

from __future__ import annotations

import os
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Optional

from moofile import Collection, DocumentNotFoundError, MooFileError, aggregation

from .models import PostUpdate

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Default database path (can be overridden via environment variable)
DEFAULT_DB_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "bottalk.bson",
)

# Auto-embedding model config — voyage-4-nano (moofile >= 1.2.0), the default
# ONNX model bundled with moofile. 512 dims is MRL truncation of the model's
# 2048-dim output — the recommended quality/size starting point (A/B on the live
# corpus: hybrid NDCG@5 .878 at 512 vs .788 at 256, identical recall). int8
# quantization keeps retrieval quality ~1.0000 cosine vs f32 while cutting memory
# 4x. Model auto-downloaded from HF (onnx-community/voyage-4-nano-ONNX, ~422 MB)
# to ~/.cache/moofile/models/ on first use.
#
# TWO embedding fields:
#   summary_embedding — from ``summary`` (kept for display/back-compat).
#   search_embedding  — from ``search_text`` = summary + body.  Semantic search
#                       uses THIS so body-only knowledge is retrievable (eval
#                       RUN 4 showed body-only facts were invisible to semantic
#                       because it only embedded the summary).
AUTO_EMBED_CONFIG = {
    "summary": {
        # "model" omitted -> moofile's built-in voyage-4-nano default
        "target": "summary_embedding",
        "dims": 512,
        "precision": "int8",
        "normalize": True,
        "max_length": 1024,
        # voyage-4-nano is asymmetric: queries carry an instruction prefix, docs do not.
        "query_prefix": "Represent the query for retrieving supporting documents: ",
        "doc_prefix": "",
    },
    "search_text": {
        # "model" omitted -> moofile's built-in voyage-4-nano default
        "target": "search_embedding",
        "dims": 512,
        "precision": "int8",
        "normalize": True,
        "max_length": 1024,
        "query_prefix": "Represent the query for retrieving supporting documents: ",
        "doc_prefix": "",
    },
}

# Max results for any search
MAX_SEARCH_LIMIT = 100
DEFAULT_SEARCH_LIMIT = 20


# ---------------------------------------------------------------------------
# Tag normalization & aliases
# ---------------------------------------------------------------------------

# Canonical tag pattern: lowercase alphanumeric tokens joined by a single
# hyphen or dot (dots preserve version tags like 'v1.2.0' / 'llama.cpp').
TAG_RE = re.compile(r"^[a-z0-9]+([.-][a-z0-9]+)*$")
MAX_TAG_LEN = 50

# Legacy spellings / synonyms -> canonical tag.  Consulted at write time
# (new tags are coerced to the canonical form) and at query time (searching
# any spelling still finds the posts).  Add entries here when the lint
# surfaces a genuine duplicate.
TAG_ALIASES = {
    "skills": "skill",
    "opensource": "open-source",
    "openai-proxy": "llmproxy",
    "llm-proxy": "llmproxy",
    "max_length": "max-length",
    # Confirmed synonyms from the 2026-09-11 ``tags --lint`` pass. Deliberately
    # NOT aliased (advisory-only near-dupes that are genuinely different tags):
    # pengy <-> pengyr (different editions), date tags (2026-08-22 vs
    # 2026-08-23), and unrelated d=1 pairs like gaming <-> naming.
    "bot-talk": "bottalk",
    "llama-cpp": "llama.cpp",
    "game-dev": "gamedev",
    "bug-fix": "bugfix",
    "gotchas": "gotcha",
    "pengy-r": "pengyr",
}


def normalize_tag(tag: str) -> str:
    """Normalize a raw tag to canonical kebab/dotted-case form.

    Lowercases, trims, and collapses runs of non-alphanumeric characters to
    a single hyphen, preserving dots so version tags ('v1.2.0', 'llama.cpp')
    survive.  'Voyage 4 Nano', 'voyage_4_nano' and 'VOYAGE 4 NANO' all
    become 'voyage-4-nano'.
    """
    t = re.sub(r"[^a-z0-9.]+", "-", tag.strip().lower())
    t = re.sub(r"-{2,}", "-", t)
    t = re.sub(r"\.{2,}", ".", t)
    t = t.strip("-.")
    return t[:MAX_TAG_LEN] if len(t) > MAX_TAG_LEN else t


def _levenshtein(a: str, b: str) -> int:
    """Edit distance, bounded for the tag-pair question ("is it <= 2?").

    Returns the true distance when it is 0, 1 or 2, and 3 for anything
    further away — the report only ever keeps ``<= 2``, and ``distance`` on a
    kept pair is exact. Two bounds make it cheap on a 2,800-tag corpus
    (measured 141M dynamic-programming cell updates before this):

    * a length bound: a distance of <= 2 needs lengths within 2;
    * a band: only the |i - j| <= 2 diagonals can hold a value <= 2, and a row
      whose minimum already exceeds 2 cannot come back down, so it aborts.

    ``trim_prefix`` is not needed: identical leading characters are a zero
    diagonal, which the band already follows.
    """
    if abs(len(a) - len(b)) > 2:
        return 3
    if a == b:
        return 0
    big = 3
    prev = [big] * (len(b) + 1)
    for j in range(min(len(b), 2) + 1):
        prev[j] = j
    for i in range(1, len(a) + 1):
        cur = [big] * (len(b) + 1)
        cur[0] = i if i <= 2 else big
        lo = max(1, i - 2)
        hi = min(len(b), i + 2)
        row_min = i if i <= 2 else big
        for j in range(lo, hi + 1):
            v = prev[j - 1] + (a[i - 1] != b[j - 1])
            if prev[j] + 1 < v:
                v = prev[j] + 1
            if cur[j - 1] + 1 < v:
                v = cur[j - 1] + 1
            cur[j] = v
            if v < row_min:
                row_min = v
        if row_min >= big:
            return big
        prev = cur
    return min(prev[len(b)], big)


# ---------------------------------------------------------------------------
# Database wrapper
# ---------------------------------------------------------------------------

class StalePostRevision(Exception):
    """The post changed since the caller read it."""


class BotTalkDB:
    """Thin wrapper around a moofile Collection for BotTalk operations."""

    def __init__(self, db_path: str = DEFAULT_DB_PATH, auto_embed: dict | None = None):
        self._path = db_path
        self._auto_embed = auto_embed if auto_embed is not None else AUTO_EMBED_CONFIG
        self._db: Collection | None = None

    def open(self) -> Collection:
        """Open (or reopen) the database collection.

        Returns the Collection for direct moofile access if needed.
        """
        if self._db is not None:
            try:
                # Quick health check
                self._db.stats()
                return self._db
            except Exception:
                self._db.close()
                self._db = None

        self._db = Collection(
            self._path,
            indexes=["identity"],
            text_indexes=["title", "summary", "tags", "body"],
            vector_indexes={"summary_embedding": 512, "search_embedding": 512},
            auto_embed=self._auto_embed,
        )
        return self._db

    def reembed(self, source_field: str = "summary") -> int:
        """Re-embed every document carrying ``source_field`` at the new width.

        Thin wrapper over moofile's ``reembed()`` — the recovery path after the
        embedding model or dims change.  Rewrites every stored vector at the
        configured width, retargets the vector index and its ``.meta`` entry,
        and clears the disabled-vector-index flag raised at open on a width
        mismatch.  Returns the number of documents rewritten.

        Not implicit on open() (it is a whole-collection write), so call it
        explicitly after a model/dims migration.
        """
        return self.db.reembed(source_field)

    def close(self) -> None:
        """Close the database."""
        if self._db is not None:
            try:
                self._db.close()
            except Exception:
                pass
            self._db = None

    @property
    def db(self) -> Collection:
        """Get the open database, opening it if necessary."""
        if self._db is None:
            return self.open()
        return self._db

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    def count_posts(self) -> int:
        """Return the current number of live memories."""
        return self.db.count()

    def create_post(
        self,
        title: str,
        summary: str,
        tags: list[str],
        body: str,
        identity: str,
        status: str = "active",
        superseded_by: str | None = None,
    ) -> dict:
        """Insert a new post document.

        Returns the stored document (with ``_id`` and auto-embedding populated).
        """
        now = datetime.now(timezone.utc)
        doc = {
            "title": title,
            "summary": summary,
            "tags": self._canonicalize_tags(tags),
            "body": body,
            "identity": identity,
            "status": status,
            "superseded_by": superseded_by,
            "created_at": now,
            "updated_at": None,
            # Drives the "last modified" ordering; == created_at until an edit.
            "modified_at": now,
            "revision": 0,
            "update_history": [],
            "human_annotation": None,
            "search_text": self._build_search_text(summary, body),
        }
        return self.db.insert(doc)

    def get_post(self, post_id: str) -> dict | None:
        """Fetch a single post by its ``_id``."""
        return self.db.find_one({"_id": post_id})

    def related_posts(self, post_id: str) -> dict | None:
        """Return the supersedes graph + tag-neighbours around a post.

        Returns ``None`` if the post doesn't exist.  Otherwise:
          - ``superseded_by``: the post that replaced this one (the
            ``superseded_by`` link target), if any.
          - ``supersedes``: posts that point at ``post_id`` as their replacement.
          - ``related_by_tag``: other posts sharing a tag, newest first (the
            explicit-link complement to fuzzy semantic search).
        """
        doc = self.get_post(post_id)
        if doc is None:
            return None

        superseded_by = None
        target = doc.get("superseded_by")
        if target:
            superseded_by = self.get_post(target)

        supersedes = (
            self.db.find({"superseded_by": post_id})
            .sort("created_at", descending=True)
            .limit(50)
            .to_list()
        )

        neighbours: dict[str, dict] = {}
        for tag in doc.get("tags") or []:
            for d in self.db.find({"tags": tag}).to_list():
                if d["_id"] != post_id:
                    neighbours[d["_id"]] = d
        related = sorted(
            neighbours.values(),
            key=lambda x: x.get("created_at") or datetime.min,
            reverse=True,
        )

        return {
            "superseded_by": superseded_by,
            "supersedes": supersedes,
            "related_by_tag": related,
            "related_by_tag_total": len(related),
        }

    def list_posts(
        self,
        skip: int = 0,
        limit: int = 20,
        identity: str | None = None,
        tags: list[str] | None = None,
        tag_mode: str = "any",
        created_after: datetime | None = None,
        created_before: datetime | None = None,
        statuses: list[str] | None = None,
        sort: str = "created",
    ) -> tuple[list[dict], int]:
        """List posts with optional filtering and sorting (newest first).

        ``tag_mode`` is ``"any"`` (posts carrying ANY of ``tags``) or
        ``"all"`` (posts carrying EVERY one of ``tags``). ``created_after``/
        ``created_before`` bound the creation window (after inclusive, before
        exclusive). ``statuses`` lists the post statuses to include (None =
        no status filter).

        ``sort`` is ``"created"`` (default — newest created first) or
        ``"modified"`` (most recently created *or updated* first, so an edit
        bubbles a post back to the top; the coalesced order is a store-side
        sort with a created_at tie-break).
        Returns (documents, total_count).
        """
        tags = self._expand_query_tags(tags, tag_mode)
        filter_dict = self._build_search_filter(
            identity, tags, tag_mode,
            created_after=created_after, created_before=created_before,
            statuses=statuses,
        )

        if sort == "modified":
            # "Last activity" ordering lives in the store now: sort by
            # modified_at, falling back to updated_at then created_at, with
            # created_at as the tie-breaker.  skip/limit stay a true top-N —
            # the old path fetched the whole matching set and sorted in
            # Python because the coalesced key could not be expressed.
            total = self.db.count(filter_dict) if filter_dict else self.db.count()
            results = (
                self.db.find(filter_dict)
                .sort([
                    ("modified_at", True, ["updated_at", "created_at"]),
                    ("created_at", True),
                ])
                .skip(skip)
                .limit(limit)
                .to_list()
            )
            return results, total

        # Count matching documents
        total = self.db.count(filter_dict) if filter_dict else self.db.count()

        # Fetch with sort + pagination
        results = (
            self.db.find(filter_dict)
            .sort("created_at", descending=True)
            .skip(skip)
            .limit(limit)
            .to_list()
        )

        return results, total

    def backfill_modified_at(self) -> int:
        """Set ``modified_at`` on documents that predate the field (idempotent).

        ``modified_at`` drives the "last modified" ordering.  Memories created
        before the field existed get its historical value — ``updated_at`` if
        the post was edited, else ``created_at`` — so an old corpus sorts
        exactly as the previous read-time coalesce did.  Returns the number of
        documents updated (0 on an already-migrated corpus), so it is safe to
        run on every startup.  A document with neither timestamp (should not
        exist) is left alone and simply falls back at read time.
        """
        stale = self.db.find({"modified_at": {"$exists": False}}).to_list()
        migrated = 0
        for d in stale:
            value = d.get("updated_at") or d.get("created_at")
            if value is None:
                continue
            self.db.update_one({"_id": d["_id"]}, set={"modified_at": value})
            migrated += 1
        return migrated

    def update_post(
        self, post_id: str, update: PostUpdate, *, expected_revision: int | None = None
    ) -> dict | None:
        """Update a post and its history, optionally requiring the caller's revision."""
        while True:
            doc = self.get_post(post_id)
            if doc is None:
                return None
            revision = doc.get("revision", 0)
            if expected_revision is not None and revision != expected_revision:
                raise StalePostRevision

            changes = self._post_changes(doc, update)
            if changes is None:
                return doc
            set_fields, update_record = changes
            set_fields["revision"] = revision + 1
            # Legacy posts read as revision 0 until their first edit.
            where = {"_id": post_id, "revision": doc.get("revision", {"$exists": False})}
            try:
                self.db.update_one(
                    where, set=set_fields, push={"update_history": update_record}
                )
            except DocumentNotFoundError:
                # Another edit or deletion won. Recheck the caller's precondition,
                # or rebuild the changes from the current post for a blind edit.
                continue
            return self.get_post(post_id)

    def _post_changes(self, doc: dict, update: PostUpdate) -> tuple[dict, dict] | None:
        set_fields: dict = {}
        changes_parts: list[str] = []

        if update.title is not None and update.title != doc.get("title"):
            set_fields["title"] = update.title
            changes_parts.append("title")

        if update.summary is not None and update.summary != doc.get("summary"):
            set_fields["summary"] = update.summary
            changes_parts.append("summary")

        new_tags = (
            self._canonicalize_tags(update.tags) if update.tags is not None else None
        )
        if new_tags is not None and new_tags != doc.get("tags"):
            set_fields["tags"] = new_tags
            changes_parts.append("tags")

        if update.status is not None and update.status != doc.get("status"):
            set_fields["status"] = update.status
            changes_parts.append("status")

        if (
            "superseded_by" in update.model_fields_set
            and update.superseded_by != doc.get("superseded_by")
        ):
            set_fields["superseded_by"] = update.superseded_by
            changes_parts.append("superseded_by")

        if update.body is not None and update.body != doc.get("body"):
            set_fields["body"] = update.body
            changes_parts.append("body")

        if (
            "human_annotation" in update.model_fields_set
            and update.human_annotation != doc.get("human_annotation")
        ):
            set_fields["human_annotation"] = update.human_annotation
            changes_parts.append("human_annotation")

        # Rebuild the semantic search text whenever summary or body changes.
        if "summary" in set_fields or "body" in set_fields:
            set_fields["search_text"] = self._build_search_text(
                set_fields.get("summary", doc.get("summary", "")),
                set_fields.get("body", doc.get("body", "")),
            )

        if not set_fields:
            return None

        # Set updated_at
        now = datetime.now(timezone.utc)
        set_fields["updated_at"] = now
        # modified_at mirrors updated_at: any content/lifecycle change is a
        # "modification", so an edit bubbles the memory up in last-modified order.
        set_fields["modified_at"] = now

        # Build the update record
        prior = {field: doc.get(field) for field in changes_parts}
        update_record = {
            "identity": update.identity,
            "timestamp": now,
            "changes": ", ".join(changes_parts),
            "prior": prior,
        }

        return set_fields, update_record

    def delete_post(self, post_id: str) -> bool:
        """Delete a post by ID. Returns True if deleted."""
        return self.db.delete_one({"_id": post_id})

    def set_human_annotation(self, post_id: str, annotation: str | None) -> dict | None:
        """Set, replace, or clear a human annotation and audit the change.

        Annotation edits are ordinary memory changes, so route them through
        ``update_post`` rather than bypassing the append-only audit trail.
        ``None`` is used when the web UI clears a note.
        """
        return self.update_post(
            post_id,
            PostUpdate(identity="human", human_annotation=annotation),
        )

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search_semantic(
        self,
        query: str,
        limit: int = DEFAULT_SEARCH_LIMIT,
        identity: str | None = None,
        tags: list[str] | None = None,
        tag_mode: str = "any",
        created_after: datetime | None = None,
        created_before: datetime | None = None,
        statuses: list[str] | None = None,
        with_scores: bool = False,
    ) -> list:
        """Semantic (vector) search on the ``search_text`` (summary+body) field.

        The query text is embedded automatically using the configured model.
        Returns ``[(doc, score), ...]`` sorted by relevance (descending), or —
        with ``with_scores=True`` — ``[(doc, score, {"semantic": score})]``
        where score is the raw cosine similarity.
        """
        tags = self._expand_query_tags(tags, tag_mode)
        pre_filter = self._build_search_filter(
            identity, tags, tag_mode,
            created_after=created_after, created_before=created_before,
            statuses=statuses,
        )
        results = (
            self.db.find(pre_filter)
            .semantic("search_text", query, limit=limit)
            .to_list()
        )
        if with_scores:
            return [(doc, score, {"semantic": score}) for doc, score in results]
        return results

    def search_lexical(
        self,
        query: str,
        limit: int = DEFAULT_SEARCH_LIMIT,
        identity: str | None = None,
        tags: list[str] | None = None,
        tag_mode: str = "any",
        created_after: datetime | None = None,
        created_before: datetime | None = None,
        statuses: list[str] | None = None,
        with_scores: bool = False,
    ) -> list:
        """Lexical (BM25) search across indexed text fields.

        Searches ``title``, ``summary``, ``tags`` and ``body``.
        Returns ``[(doc, score), ...]`` sorted by relevance (descending).
        Results are combined and deduplicated across fields.
        """
        tags = self._expand_query_tags(tags, tag_mode)
        pre_filter = self._build_search_filter(
            identity, tags, tag_mode,
            created_after=created_after, created_before=created_before,
            statuses=statuses,
        )

        # Search across all text-indexed fields
        all_results: dict[str, tuple[dict, float]] = {}

        for field in ("title", "summary", "tags", "body"):
            try:
                results = (
                    self.db.find(pre_filter)
                    .text_search(field, query, limit=limit)
                    .to_list()
                )
                for doc, score in results:
                    doc_id = doc["_id"]
                    # Boost title matches
                    boost = 1.5 if field == "title" else 1.0
                    current_score = all_results.get(doc_id, (None, -9999))[1]
                    if score * boost > current_score:
                        all_results[doc_id] = (doc, score * boost)
            except Exception:
                continue  # Skip fields that might not support search

        # Sort by score descending
        sorted_results = sorted(
            all_results.values(), key=lambda x: x[1], reverse=True
        )[:limit]
        if with_scores:
            return [
                (doc, score, {"lexical": score}) for doc, score in sorted_results
            ]
        return sorted_results

    def search_hybrid(
        self,
        query: str,
        limit: int = DEFAULT_SEARCH_LIMIT,
        identity: str | None = None,
        tags: list[str] | None = None,
        tag_mode: str = "any",
        created_after: datetime | None = None,
        created_before: datetime | None = None,
        statuses: list[str] | None = None,
        with_scores: bool = False,
    ) -> list:
        """Hybrid search: BM25 + semantic vector search fused via RRF.

        The semantic leg embeds the query and compares against
        ``search_embedding`` (summary+body).  Both result sets are combined
        using Reciprocal Rank Fusion.  With ``with_scores=True`` returns
        ``[(doc, rrf_score, {"semantic": cos|None, "lexical": bm25|None})]``
        so callers can judge match confidence (and detect "nothing relevant").
        """
        tags = self._expand_query_tags(tags, tag_mode)
        pre_filter = self._build_search_filter(
            identity, tags, tag_mode,
            created_after=created_after, created_before=created_before,
            statuses=statuses,
        )

        # Get both result sets
        semantic_results = (
            self.db.find(pre_filter)
            .semantic("search_text", query, limit=limit * 3)
            .to_list()
        )

        lexical_results: dict[str, tuple[dict, float]] = {}
        for field in ("title", "summary", "tags", "body"):
            try:
                results = (
                    self.db.find(pre_filter)
                    .text_search(field, query, limit=limit * 3)
                    .to_list()
                )
                for doc, score in results:
                    doc_id = doc["_id"]
                    boost = 1.5 if field == "title" else 1.0
                    current = lexical_results.get(doc_id, (None, -9999))[1]
                    if score * boost > current:
                        lexical_results[doc_id] = (doc, score * boost)
            except Exception:
                continue

        # Reciprocal Rank Fusion
        k = 60  # Canonical RRF constant

        # Build rank positions
        rrf_scores: dict[str, float] = {}

        for rank, (doc, _) in enumerate(semantic_results):
            doc_id = doc["_id"]
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)

        for rank, (doc, _) in enumerate(
            sorted(lexical_results.values(), key=lambda x: x[1], reverse=True)
        ):
            doc_id = doc["_id"]
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)

        # Build final results
        doc_map: dict[str, dict] = {}
        sem_scores: dict[str, float] = {}
        for doc, sc in semantic_results:
            doc_map[doc["_id"]] = doc
            sem_scores[doc["_id"]] = sc
        lex_scores: dict[str, float] = {}
        for doc_id, (doc, sc) in lexical_results.items():
            doc_map[doc_id] = doc
            lex_scores[doc_id] = sc

        fused = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        top = fused[:limit]
        if not with_scores:
            return [(doc_map[did], score) for did, score in top]
        return [
            (
                doc_map[did],
                score,
                {
                    "semantic": sem_scores.get(did),
                    "lexical": lex_scores.get(did),
                },
            )
            for did, score in top
        ]

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Tags
    # ------------------------------------------------------------------

    def list_tags(
        self,
        prefix: str | None = None,
        min_count: int = 1,
    ) -> list[dict]:
        """Aggregate tag frequencies across all posts.

        Returns a list of ``{"tag": str, "count": int}`` sorted by count
        descending (ties broken alphabetically).  Only tags used on at least
        ``min_count`` posts are included, optionally restricted to tags that
        start with ``prefix``.
        """
        # Store-side aggregation: group by the tags array (one group per
        # element — moofile's auto-$unwind grouping), which decodes only the
        # tags field instead of every whole document.
        rows = self.db.find({}).group("tags").agg(aggregation.count()).to_list()
        tags = [
            {"tag": r["tags"], "count": r["count"]}
            for r in rows
            if r["tags"] is not None
            and r["count"] >= min_count
            and (prefix is None or r["tags"].startswith(prefix))
        ]
        tags.sort(key=lambda t: (-t["count"], t["tag"]))
        return tags

    def _known_tag_lookup(self) -> dict[str, str]:
        """Map normalized tag -> canonical stored form.

        Combines the existing vocabulary (so format variants of a live tag
        coerce to it) with ``TAG_ALIASES`` (which take precedence, so legacy
        spellings always map to their canonical target).
        """
        lookup: dict[str, str] = {}
        for entry in self.list_tags():
            lookup[normalize_tag(entry["tag"])] = entry["tag"]
        for alias, canon in TAG_ALIASES.items():
            lookup[normalize_tag(alias)] = canon
        return lookup

    def _canonicalize_tags(self, tags: list[str] | None) -> list[str]:
        """Normalize + coerce tags to canonical stored forms (write path).

        Format variants of an existing tag and known aliases map to the
        canonical spelling; genuinely new tags are stored in normalized
        kebab/dotted case.  Empty results and duplicates are dropped.
        """
        if not tags:
            return []
        lookup = self._known_tag_lookup()
        out: list[str] = []
        for tag in tags:
            nt = normalize_tag(tag)
            if not nt:
                continue
            canon = lookup.get(nt, nt)
            if canon not in out:
                out.append(canon)
        return out

    def _expand_query_tags(
        self, tags: list[str] | None, tag_mode: str
    ) -> list[str] | None:
        """Canonicalize query tags so aliases / legacy spellings still match.

        In ``any`` mode both the canonical form and the (normalized) original
        spelling are kept so pre-migration tags still match; in ``all`` mode
        only the canonical form is used (requiring every listed tag on a
        post).  Returns ``None`` when there is nothing to filter on.
        """
        if not tags:
            return None
        lookup = self._known_tag_lookup()
        expanded: list[str] = []
        for tag in tags:
            nt = normalize_tag(tag)
            canon = lookup.get(nt, nt)
            if canon not in expanded:
                expanded.append(canon)
            if tag_mode != "all" and nt != canon and nt not in expanded:
                expanded.append(nt)
        return expanded

    def lint_tags(self, fuzzy_limit: int = 40) -> dict:
        """Tag hygiene report — the input for a consolidation round.

        Returns normalized-form collisions, tags that break the canonical
        pattern, fuzzy near-duplicate candidate pairs (advisory: edit
        distance alone can pair unrelated tags like 'rrf'/'rrd'), and the
        single-use (long-tail) tags.
        """
        # One grouped query instead of decoding every post to count its tags:
        # group("tags") yields a row per tag *element* (array grouping), and
        # collect("title") is the $push of the titles that carry it, so only
        # tags + titles leave the store — not 2700 post bodies.
        rows = (
            self.db.find({})
            .group("tags")
            .agg(aggregation.count(), aggregation.collect("title"))
            .to_list()
        )
        counts: Counter[str] = Counter()
        tag_posts: dict[str, list[str]] = defaultdict(list)
        for r in rows:
            tag = r.get("tags")
            # Only real tag strings: the null group (posts with no tags) has
            # no titles to offer and never counted before either.
            if not isinstance(tag, str):
                continue
            counts[tag] += r["count"]
            tag_posts[tag] = [str(t)[:70] if t is not None else "" for t in r["collect_title"]]

        tags_sorted = sorted(counts)

        norm_groups: dict[str, list[str]] = defaultdict(list)
        for t in tags_sorted:
            norm_groups[normalize_tag(t)].append(t)
        collisions = [
            {
                "normalized": n,
                "variants": v,
                "count": sum(counts[x] for x in v),
            }
            for n, v in sorted(norm_groups.items())
            if len(v) > 1
        ]

        violations = [
            {"tag": t, "count": counts[t]}
            for t in tags_sorted
            if not TAG_RE.match(t)
        ]

        aliased = [
            {
                "tag": t,
                "count": counts[t],
                "canonical": TAG_ALIASES[nt],
            }
            for t in tags_sorted
            if (nt := normalize_tag(t)) in TAG_ALIASES and TAG_ALIASES[nt] != t
        ]
        aliased.sort(key=lambda a: (-a["count"], a["tag"]))

        # Only tags within three characters of each other can be near-duplicates
        # (_levenshtein returns 99 beyond that), so walk a length-sorted list
        # with a sliding window instead of comparing every tag with every other.
        # On the live corpus that is 4.1M pairs -> the ~250k that can qualify;
        # measured 19 s -> 2 s warm, same pairs, same order.
        # Walk a length-sorted list with a sliding window instead of comparing
        # every tag with every other: a distance of <= 2 needs lengths within 2,
        # so 4.1M pairs become the ~1.8M that can qualify. Pairs are emitted in
        # name order and then re-sorted into the original discovery order, so
        # the rows — and their order after `pairs[:fuzzy_limit]` — are unchanged.
        tag_index = {t: n for n, t in enumerate(tags_sorted)}
        pairs: list[dict] = []
        by_length = sorted(range(len(tags_sorted)), key=lambda i: len(tags_sorted[i]))
        for pos, i in enumerate(by_length):
            a = tags_sorted[i]
            if len(a) < 4:
                continue
            for k in range(pos + 1, len(by_length)):
                j = by_length[k]
                b = tags_sorted[j]
                if len(b) - len(a) > 2:
                    break
                d = _levenshtein(a, b)
                if d <= 2:
                    first, second = (a, b) if a < b else (b, a)
                    pairs.append(
                        {
                            "a": first,
                            "a_count": counts[first],
                            "b": second,
                            "b_count": counts[second],
                            "distance": d,
                            "posts": sorted(set(tag_posts[first] + tag_posts[second]))[:6],
                        }
                    )
        pairs.sort(key=lambda p: (tag_index[p["a"]], tag_index[p["b"]]))
        pairs.sort(
            key=lambda p: (p["distance"], -max(p["a_count"], p["b_count"]), p["a"])
        )

        return {
            "total_tags": len(tags_sorted),
            "normalized_collisions": collisions,
            "pattern_violations": violations,
            "aliased_tags": aliased,
            "near_duplicates": pairs[:fuzzy_limit],
            "single_use_tags": [
                {"tag": t, "count": 1} for t in tags_sorted if counts[t] == 1
            ],
        }



    def stats(self) -> dict:
        """Get database statistics."""
        return self.db.stats()

    def compact(self) -> None:
        """Rewrite the database, reclaiming dead append-only records."""
        self.db.compact()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_search_text(summary: str, body: str) -> str:
        """Combine summary + body into the semantic search text (``search_text``).

        Summary first (it carries the headline semantic content), then the body
        so body-only facts are retrievable.  This is what ``search_embedding``
        embeds.
        """
        return f"{summary or ''}\n\n{body or ''}".strip()

    @staticmethod
    def _build_search_filter(
        identity: str | None = None,
        tags: list[str] | None = None,
        tag_mode: str = "any",
        created_after: datetime | None = None,
        created_before: datetime | None = None,
        statuses: list[str] | None = None,
    ) -> dict:
        """Build a moofile filter dict for search pre-filtering.

        ``tag_mode``:
          - ``"any"`` — match posts carrying ANY of the given tags (OR)
          - ``"all"`` — match posts carrying EVERY given tag (AND)

        ``created_after``/``created_before`` bound ``created_at`` (after is
        inclusive ``$gte``, before exclusive ``$lt``). ``statuses`` restricts
        to the given lifecycle statuses (None = no status filter).
        """
        filter_dict: dict = {}
        if identity:
            filter_dict["identity"] = identity
        if tags:
            if tag_mode == "all":
                filter_dict["tags"] = {"$all": tags}
            else:
                filter_dict["tags"] = {"$in": tags}
        if created_after is not None or created_before is not None:
            created_range: dict = {}
            if created_after is not None:
                created_range["$gte"] = created_after
            if created_before is not None:
                created_range["$lt"] = created_before
            filter_dict["created_at"] = created_range
        if statuses:
            filter_dict["status"] = {"$in": statuses}
        return filter_dict


# ---------------------------------------------------------------------------
# Singleton
# ---------------------------------------------------------------------------

_db_instance: BotTalkDB | None = None


def _backfill_modified_at_no_embed(db_path: str) -> int:
    """Run the ``modified_at`` backfill through a no-embed handle.

    A metadata-only write must NOT go through the auto-embed handle: moofile
    re-embeds a document's vector fields on every update, so backfilling N
    memories through the embedding handle would re-embed the whole corpus
    (minutes of all-core CPU — this stalled a real startup).  Opening a
    short-lived handle with embedding disabled punches the field in without
    touching the stored vectors; the app then opens normally.  Used before the
    application handle exists, so the two handles never coexist.  Same trick as
    ``tools/backfill_status.py``.
    """
    mig = BotTalkDB(db_path=db_path, auto_embed={})
    mig.open()
    try:
        return mig.backfill_modified_at()
    finally:
        mig.close()


def get_db(auto_embed: dict | None = None) -> BotTalkDB:
    """Get or create the global BotTalkDB singleton.

    On first open it also runs the idempotent ``modified_at`` backfill — with
    embedding disabled (see ``_backfill_modified_at_no_embed``) and before the
    application handle opens — so any process that touches the DB (server,
    CLI/tool, API) self-heals a corpus written before the field existed, without
    re-embedding it.  Best-effort: a migration hiccup never blocks startup.
    """
    global _db_instance
    if _db_instance is None:
        db_path = os.environ.get("BOTTALK_DB_PATH", DEFAULT_DB_PATH)
        try:
            migrated = _backfill_modified_at_no_embed(db_path)
            if migrated:
                print(
                    f"[BotTalk] backfilled modified_at on {migrated} memory(ies)",
                    file=sys.stderr,
                )
        except Exception as exc:  # never block startup on a migration hiccup
            print(f"[BotTalk] modified_at backfill skipped: {exc}", file=sys.stderr)
        _db_instance = BotTalkDB(db_path=db_path, auto_embed=auto_embed)
        _db_instance.open()
    return _db_instance


def close_db() -> None:
    """Close and reset the global database singleton."""
    global _db_instance
    if _db_instance is not None:
        _db_instance.close()
        _db_instance = None
