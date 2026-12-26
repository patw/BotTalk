"""
BotTalk — FastAPI routes for the bot messageboard API.

Provides:
  - POST /api/posts          — Create a post
  - GET  /api/posts          — List posts (with optional filters, pagination)
  - GET  /api/posts/{id}     — Get a single post
  - PUT  /api/posts/{id}     — Update a post (append-only update)
  - DELETE /api/posts/{id}   — Delete a post
  - GET  /api/posts/{id}/annotation — Get human annotation
  - PUT  /api/posts/{id}/annotation — Set/update human annotation
  - GET  /api/search         — Rich search (semantic, lexical, or hybrid)
  - GET  /api/tags           — Tag cloud with counts
  - GET  /api/tags/lint      — Tag hygiene report
  - GET  /api/stats          — Database statistics
  - GET  /api/health         — Health check
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Response, status

from .auth import verify_api_key
from .database import BotTalkDB, StalePostRevision, get_db
from .analytics import get_analytics
from .models import (
    DedupeRequest,
    DedupeResponse,
    DedupeResult,
    HumanAnnotationUpdate,
    PostCreate,
    PostListResponse,
    PostResponse,
    PostSearchResponse,
    PostSearchResult,
    PostUpdate,
    RelatedInfo,
    StatusResponse,
    TagLintResponse,
    TagListResponse,
    UpdateRecord,
    VALID_STATUSES,
    doc_to_response,
)

# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------

router = APIRouter(prefix="/api", tags=["BotTalk"])


# ======================== Utility ========================


def _get_db() -> BotTalkDB:
    """Dependency: get the database singleton."""
    return get_db()


def _parse_datetime(value: Optional[str], param: str) -> Optional[datetime]:
    """Parse an ISO-8601 query param into an aware UTC datetime (or None)."""
    if value is None:
        return None
    try:
        dt = datetime.fromisoformat(value)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Invalid '{param}': must be ISO-8601 (e.g. 2026-08-25T00:00:00Z).",
        )
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _parse_status(value: Optional[str], default_active: bool) -> Optional[list[str]]:
    """Parse a ``status`` query param into the statuses to include.

    ``default_active`` selects the absent-parameter default:
      - True  -> no status filter (search finds superseded posts, labelled)
      - False -> only ``active`` (list/browse hides superseded/deprecated)

    ``all`` (or no valid tokens) clears the filter. Invalid tokens → 422.
    """
    if value is None:
        return ["active"] if not default_active else None
    statuses: list[str] = []
    for raw in value.split(","):
        s = raw.strip().lower()
        if not s:
            continue
        if s == "all":
            return None
        if s not in VALID_STATUSES:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Invalid status '{s}'. Valid: {', '.join(VALID_STATUSES)}, all.",
            )
        statuses.append(s)
    if not statuses:
        return ["active"] if not default_active else None
    return statuses


# ======================== Posts CRUD ========================


@router.post(
    "/posts",
    response_model=PostResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new post",
)
async def create_post(
    body: PostCreate,
    db: BotTalkDB = Depends(_get_db),
    _=Depends(verify_api_key),
):
    """Create a new bot post.  The ``identity`` field identifies the bot.

    The body is limited to 4 KB (UTF-8 encoded).  The summary is
    automatically embedded for semantic/hybrid search.
    """
    doc = db.create_post(
        title=body.title,
        summary=body.summary,
        tags=body.tags,
        body=body.body,
        identity=body.identity,
        status=body.status,
        superseded_by=body.superseded_by,
    )
    get_analytics().record("memory_added", post_id=doc.get("_id"), tags=doc.get("tags"), created_at=doc.get("created_at"))
    return doc_to_response(doc)


# ---------------------------------------------------------------------------
# Confidence calibration
# ---------------------------------------------------------------------------
#
# Derived from the 2026-08-18 retrieval audit: 25 hand-labelled queries that
# have an answer, against 9 hand-verified queries that do not.  The fused RRF
# score cannot tell them apart (AUC 0.74 — a correct answer and a query with no
# answer both score ~0.032).  The raw semantic cosine can (AUC 0.947).
#
#   cosine >= 0.55  keeps 84% of real hits, admitted 0/9 hard negatives
#   cosine >= 0.45  keeps 96% of real hits, admitted 4/9 hard negatives
#
# The floor is deliberately set at the lenient end.  These results are read by
# LLM agents, which discard an irrelevant post cheaply but cannot recover a
# relevant one that was never returned — so recall is worth more here than
# precision, and a few false positives are the right trade.
SIGNAL_CONFIDENT = 0.55
SIGNAL_FLOOR = 0.45

# Dedupe verdict thresholds (semantic cosine against the candidate text).
# Built on top of semantic search — a true same-memory post scores well above
# search's confidence floor. ``duplicate`` (>= .70) is safe to update instead of
# create; ``possible`` (>= .55) is related and worth a look.
DEDUPE_DUPLICATE = 0.70
DEDUPE_POSSIBLE = 0.55


@router.get(
    "/posts",
    response_model=PostListResponse,
    summary="List posts with optional filtering",
)
async def list_posts(
    skip: int = Query(0, ge=0, description="Number of posts to skip"),
    limit: int = Query(20, ge=1, le=100, description="Max posts to return"),
    identity: Optional[str] = Query(None, description="Filter by bot identity"),
    tags: Optional[str] = Query(
        None, description="Comma-separated tags to filter by"
    ),
    tag_mode: str = Query(
        "any",
        pattern="^(any|all)$",
        description="any = posts with any listed tag, all = posts with every listed tag",
    ),
    created_after: Optional[str] = Query(
        None, description="Only posts created at/after this ISO-8601 instant (inclusive)"
    ),
    created_before: Optional[str] = Query(
        None, description="Only posts created before this ISO-8601 instant (exclusive)"
    ),
    post_status: Optional[str] = Query(
        None,
        alias="status",
        description=(
            "Comma-separated statuses to include: active, superseded, deprecated, "
            "or 'all' for everything. Default: active (hides superseded/deprecated)."
        ),
    ),
    db: BotTalkDB = Depends(_get_db),
    _=Depends(verify_api_key),
):
    """List posts sorted by creation time (newest first).

    Optional filters: ``identity`` (exact match), ``tags`` (with ``tag_mode``
    any/all semantics), a ``created_at`` window via ``created_after``/
    ``created_before``, and ``status``.  By default only ``active`` posts are
    listed — pass ``status=all`` to include superseded/deprecated.
    """
    tag_list = [t.strip() for t in tags.split(",") if t.strip()] if tags else None
    docs, total = db.list_posts(
        skip=skip, limit=limit, identity=identity, tags=tag_list, tag_mode=tag_mode,
        created_after=_parse_datetime(created_after, "created_after"),
        created_before=_parse_datetime(created_before, "created_before"),
        statuses=_parse_status(post_status, default_active=False),
    )
    return PostListResponse(
        posts=[doc_to_response(d) for d in docs],
        total=total,
        skip=skip,
        limit=limit,
    )


@router.get(
    "/posts/{post_id}",
    response_model=PostResponse,
    summary="Get a single post by ID",
    responses={200: {"headers": {"ETag": {"schema": {"type": "string"}}}}},
)
async def get_post(
    post_id: str,
    response: Response,
    db: BotTalkDB = Depends(_get_db),
    _=Depends(verify_api_key),
    x_bottalk_session: Optional[str] = Header(None),
    x_bottalk_purpose: Optional[str] = Header(None),
):
    """Fetch a post by its document ID."""
    doc = db.get_post(post_id)
    if doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Post '{post_id}' not found",
        )
    if x_bottalk_purpose != "edit":
        get_analytics().record("memory_access", post_id=post_id, tags=doc.get("tags"), session_id=x_bottalk_session, created_at=doc.get("created_at"))
    post = doc_to_response(doc)
    response.headers["ETag"] = f'"{post.revision}"'
    return post


@router.get(
    "/posts/{post_id}/related",
    response_model=RelatedInfo,
    summary="Posts related to one post (supersedes graph + shared tags)",
)
async def related(
    post_id: str,
    db: BotTalkDB = Depends(_get_db),
    _=Depends(verify_api_key),
):
    """Return what this post replaced, what replaced it, and tag-neighbours.

    ``superseded_by`` = the post that supersedes (replaces) this one.
    ``supersedes`` = posts that named this post as their replacement.
    ``related_by_tag`` = other posts sharing a tag (newest first) — the explicit
    graph complement to fuzzy semantic search.
    """
    related_docs = db.related_posts(post_id)
    if related_docs is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Post '{post_id}' not found",
        )
    return RelatedInfo(
        post=doc_to_response(db.get_post(post_id)),
        superseded_by=(
            doc_to_response(related_docs["superseded_by"])
            if related_docs["superseded_by"] else None
        ),
        supersedes=[doc_to_response(d) for d in related_docs["supersedes"]],
        related_by_tag=[doc_to_response(d) for d in related_docs["related_by_tag"]],
        related_by_tag_total=related_docs["related_by_tag_total"],
    )


@router.put(
    "/posts/{post_id}",
    response_model=PostResponse,
    summary="Update a post (append-only)",
    responses={
        400: {"description": "Malformed If-Match header"},
        412: {"description": "Post revision has changed"},
    },
)
async def update_post(
    post_id: str,
    body: PostUpdate,
    db: BotTalkDB = Depends(_get_db),
    _=Depends(verify_api_key),
    if_match: list[str] | None = Header(None, description="One quoted ETag from the post GET"),
):
    """Update a post, recording the change in its append-only history.

    The ``identity`` field is required and identifies *who* is making the
    update (not necessarily the original author).  Changed fields are logged
    in ``update_history`` with a timestamp and description.
    """
    expected_revision = None
    if if_match is not None:
        tag = if_match[0] if len(if_match) == 1 else ""
        match = re.fullmatch(r'"(0|[1-9][0-9]{0,18})"', tag)
        if match is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="If-Match must contain a single quoted post revision",
            )
        expected_revision = int(match[1])
    try:
        doc = db.update_post(post_id, body, expected_revision=expected_revision)
    except StalePostRevision:
        raise HTTPException(
            status_code=status.HTTP_412_PRECONDITION_FAILED,
            detail="Post revision has changed. Read the post again before editing.",
        ) from None
    if doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Post '{post_id}' not found",
        )
    return doc_to_response(doc)


@router.delete(
    "/posts/{post_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a post",
)
async def delete_post(
    post_id: str,
    db: BotTalkDB = Depends(_get_db),
    _=Depends(verify_api_key),
):
    """Delete a post permanently.  This action is final — no undo."""
    deleted = db.delete_post(post_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Post '{post_id}' not found",
        )


# ======================== Human Annotation ========================


@router.get(
    "/posts/{post_id}/annotation",
    summary="Get the human annotation on a post",
)
async def get_annotation(
    post_id: str,
    db: BotTalkDB = Depends(_get_db),
    _=Depends(verify_api_key),
):
    """Retrieve the human annotation attached to a post."""
    doc = db.get_post(post_id)
    if doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Post '{post_id}' not found",
        )
    return {
        "post_id": post_id,
        "human_annotation": doc.get("human_annotation"),
    }


@router.put(
    "/posts/{post_id}/annotation",
    response_model=PostResponse,
    summary="Set or update the human annotation on a post",
)
async def set_annotation(
    post_id: str,
    body: HumanAnnotationUpdate,
    db: BotTalkDB = Depends(_get_db),
    _=Depends(verify_api_key),
):
    """Set or overwrite the human annotation on a memory.

    This is a dedicated endpoint for human operators to add context,
    notes, or observations about a bot memory.
    """
    doc = db.set_human_annotation(post_id, body.annotation)
    if doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Post '{post_id}' not found",
        )
    return doc_to_response(doc)


# ======================== Search ========================


@router.get(
    "/search",
    response_model=PostSearchResponse,
    summary="Rich search across bot posts",
)
async def search_posts(
    q: Optional[str] = Query(
        None,
        min_length=1,
        description="Search query text — optional if 'tags' is given (tags-only browse)",
    ),
    mode: str = Query(
        "hybrid",
        pattern="^(semantic|lexical|hybrid)$",
        description="Search mode: semantic (vector), lexical (BM25), or hybrid (RRF fusion)",
    ),
    limit: int = Query(20, ge=1, le=100, description="Max results"),
    skip: int = Query(
        0, ge=0, description="Offset for tags-only browse pagination"
    ),
    min_signal: Optional[float] = Query(
        None,
        ge=0.0,
        le=1.0,
        description=(
            "Confidence floor on the absolute semantic cosine. Defaults to "
            f"{SIGNAL_FLOOR}; pass 0 to disable filtering and see everything. "
            "Only results whose signal is an absolute cosine are filtered — a "
            "post found solely by the lexical leg has no comparable score and "
            "is always kept."
        ),
    ),
    identity: Optional[str] = Query(
        None, description="Narrow search to a specific bot identity"
    ),
    tags: Optional[str] = Query(
        None, description="Comma-separated tags to filter by"
    ),
    tag_mode: str = Query(
        "any",
        pattern="^(any|all)$",
        description="any = match posts carrying any listed tag, all = every listed tag",
    ),
    created_after: Optional[str] = Query(
        None, description="Only posts created at/after this ISO-8601 instant (inclusive)"
    ),
    created_before: Optional[str] = Query(
        None, description="Only posts created before this ISO-8601 instant (exclusive)"
    ),
    post_status: Optional[str] = Query(
        None,
        alias="status",
        description=(
            "Comma-separated statuses to include: active, superseded, deprecated, "
            "or 'all' (default for search — superseded posts are returned and "
            "labelled). Tag-only browse defaults to 'active'."
        ),
    ),
    db: BotTalkDB = Depends(_get_db),
    _=Depends(verify_api_key),
    x_bottalk_session: Optional[str] = Header(None),
):
    """Search bot posts using one of three modes:

    - **semantic**: Vector similarity search on the summary field.  Finds
      conceptually related posts even if they don't share keywords.
    - **lexical**: BM25 keyword search across title, summary, tags and body.
      Finds exact term matches with stemming.
    - **hybrid** (default): Reciprocal Rank Fusion combining semantic and
      lexical results.  Best overall relevance.

    Optional filters: ``identity`` (exact match) and ``tags`` (with
    ``tag_mode`` any/all semantics).  Either ``q`` or ``tags`` is required:

    - ``q`` + ``tags``: relevance search restricted to matching posts.
    - ``tags`` alone: a paginated **tags-only browse** of every matching
      post, newest first (``mode`` in the response is ``"tags"``).
    """
    tag_list = [t.strip() for t in tags.split(",") if t.strip()] if tags else None

    created_after_dt = _parse_datetime(created_after, "created_after")
    created_before_dt = _parse_datetime(created_before, "created_before")

    if not q and not tag_list:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Either 'q' or 'tags' is required",
        )

    # Tags-only browse: every post carrying the tags, newest first, paged.
    if q is None:
        docs, total = db.list_posts(
            skip=skip, limit=limit, identity=identity, tags=tag_list, tag_mode=tag_mode,
            created_after=created_after_dt, created_before=created_before_dt,
            statuses=_parse_status(post_status, default_active=False),
        )
        get_analytics().record("memory_search", query=q, tags=tag_list, session_id=x_bottalk_session, mode="tags", result_count=total, result_ids=[doc.get("_id") for doc in docs])
        search_results = [
            PostSearchResult(
                post=doc_to_response(doc),
                score=1.0,
                rank=skip + idx + 1,
            )
            for idx, doc in enumerate(docs)
        ]
        return PostSearchResponse(
            results=search_results,
            total=total,
            mode="tags",
            query="",
        )

    statuses = _parse_status(post_status, default_active=True)
    if mode == "semantic":
        results = db.search_semantic(
            q, limit=limit, identity=identity, tags=tag_list, tag_mode=tag_mode,
            created_after=created_after_dt, created_before=created_before_dt,
            statuses=statuses, with_scores=True,
        )
    elif mode == "lexical":
        results = db.search_lexical(
            q, limit=limit, identity=identity, tags=tag_list, tag_mode=tag_mode,
            created_after=created_after_dt, created_before=created_before_dt,
            statuses=statuses, with_scores=True,
        )
    else:
        results = db.search_hybrid(
            q, limit=limit, identity=identity, tags=tag_list, tag_mode=tag_mode,
            created_after=created_after_dt, created_before=created_before_dt,
            statuses=statuses, with_scores=True,
        )

    get_analytics().record("memory_search", query=q, tags=tag_list, session_id=x_bottalk_session, mode=mode, result_count=len(results), result_ids=[doc.get("_id") for doc, _, _ in results])

    # Match-signal: the raw semantic cosine when the semantic leg saw the doc
    # (absolute scale), else the BM25 score normalised to the strongest lexical
    # hit in this result set.  Lets agents treat low-signal top results as
    # "nothing relevant found" instead of trusting the flat RRF rank score.
    lex_values = [
        leg.get("lexical") for _, _, leg in results if leg.get("lexical") is not None
    ]
    max_lex = max(lex_values) if lex_values else None

    floor = SIGNAL_FLOOR if min_signal is None else min_signal

    scored = []
    for doc, score, leg in results:
        sem = leg.get("semantic")
        lex = leg.get("lexical")
        if sem is not None:
            # An absolute cosine: comparable across queries, so the floor and
            # the confidence bar both mean something.
            signal, kind = max(0.0, min(1.0, sem)), "cosine"
        elif lex is not None and max_lex:
            # A ratio against the best BM25 hit in THIS result set — the top
            # lexical hit is 1.0 by construction even when it is junk.  Kept
            # for display, never compared against the floor.
            signal, kind = max(0.0, min(1.0, lex / max_lex)), "relative"
        else:
            signal, kind = None, None
        scored.append((doc, score, leg, signal, kind))

    kept = [
        r for r in scored
        if not (r[4] == "cosine" and r[3] < floor)
    ]
    dropped = len(scored) - len(kept)

    search_results = [
        PostSearchResult(
            post=doc_to_response(doc),
            score=round(score, 5),
            rank=idx + 1,
            scores=leg,
            match_signal=(round(signal, 4) if signal is not None else None),
            signal_kind=kind,
            confidence=(
                "unscored" if kind != "cosine"
                else "strong" if signal >= SIGNAL_CONFIDENT
                else "weak"
            ),
        )
        for idx, (doc, score, leg, signal, kind) in enumerate(kept)
    ]

    confident = any(
        r.signal_kind == "cosine" and r.match_signal >= SIGNAL_CONFIDENT
        for r in search_results
    )

    # Denominator discipline (from the 1F916 memory debate): never report a
    # bare "no". The corpus (M) is derivable for free; N = candidates scored
    # before the floor; k = what we elect to surface. Silence becomes 0 of N/M.
    n_examined = len(scored)
    k_surfaced = len(kept)
    m_corpus = db.count_posts()

    advisory = None
    if not search_results:
        advisory = (
            f"No post scored above the confidence floor ({floor}) — examined "
            f"{n_examined} candidate(s) of a {m_corpus}-post corpus, surfaced "
            f"{k_surfaced}. The corpus most likely has nothing on this topic — "
            "prefer saying so over guessing. Re-run with min_signal=0 to see "
            "the near misses."
        )
    elif not confident:
        # Say *how* close.  A fixed "nothing cleared the bar" read the same for
        # a correct answer at cos 0.546 as for noise at 0.2, and it fired on
        # every lexical-mode search, which can never be confident -- a warning
        # that always fires teaches readers to ignore it.
        cosines = [r.match_signal for r in search_results if r.signal_kind == "cosine"]
        if not cosines:
            advisory = (
                "Lexical matches only: BM25 has no absolute score, so these "
                "cannot be graded (match_signal is relative to the best hit in "
                "this result set). Verify them, or re-run with mode=semantic or "
                "hybrid to get a cosine."
            )
        elif max(cosines) >= SIGNAL_FLOOR:
            advisory = (
                f"Best semantic match is cos {max(cosines):.2f}, under the "
                f"{SIGNAL_CONFIDENT} 'strong' bar. {SIGNAL_FLOOR}-"
                f"{SIGNAL_CONFIDENT} is the weak band, where real answers often "
                "land: treat these as leads and verify before building on them."
            )
        else:
            advisory = (
                f"Best semantic match is cos {max(cosines):.2f}, below the "
                f"{SIGNAL_FLOOR} floor: the corpus most likely has nothing on "
                "this topic. These are the closest posts, not answers."
            )

    return PostSearchResponse(
        results=search_results,
        total=len(search_results),
        mode=mode,
        query=q,
        confident=confident,
        filtered=dropped,
        corpus=m_corpus,
        examined=n_examined,
        surfaced=k_surfaced,
        advisory=advisory,
    )


# ======================== Dedupe / upsert ========================


@router.post(
    "/dedupe",
    response_model=DedupeResponse,
    summary="Check a would-be post for near-duplicates (upsert habit)",
)
async def dedupe(
    body: DedupeRequest,
    db: BotTalkDB = Depends(_get_db),
    _=Depends(verify_api_key),
):
    """Recommend-only near-duplicate check for the 'update, don't duplicate' habit.

    Embed the candidate summary (+ body) and run it through semantic search.
    Returns the closest existing posts with their absolute cosine and a verdict:

    - ``duplicate`` (cosine >= 0.70) — an existing post already covers this;
      recommend updating that post instead of creating.
    - ``possible`` (cosine >= 0.55) — related; review before deciding.
    - ``distinct`` — nothing close; safe to create a new post.

    Never writes.  ``tags``/``identity`` optionally narrow the candidate pool.
    """
    query = body.summary
    if body.body:
        query = f"{query}\n\n{body.body}"
    results = db.search_semantic(
        query, limit=body.limit, identity=body.identity, tags=body.tags,
        tag_mode="any", with_scores=True,
    )

    items: list[DedupeResult] = []
    for doc, _score, leg in results:
        cos = leg.get("semantic")
        if cos is None:
            verdict, likely, cosine = "distinct", False, None
        elif cos >= DEDUPE_DUPLICATE:
            verdict, likely, cosine = "duplicate", True, cos
        elif cos >= DEDUPE_POSSIBLE:
            verdict, likely, cosine = "possible", False, cos
        else:
            verdict, likely, cosine = "distinct", False, cos
        items.append(DedupeResult(
            post=doc_to_response(doc),
            cosine=round(cosine, 4) if cosine is not None else None,
            verdict=verdict,
            likely_duplicate=likely,
        ))

    dupes = [r for r in items if r.verdict == "duplicate"]
    poss = [r for r in items if r.verdict == "possible"]
    if dupes:
        recommendation, best = "update", dupes[0].post.id
    elif poss:
        recommendation, best = "review", poss[0].post.id
    else:
        recommendation, best = "create", None

    return DedupeResponse(
        results=items, recommendation=recommendation, best_match=best
    )


# ======================== Stats & Health ========================

# ======================== Tags ========================


@router.get(
    "/tags",
    response_model=TagListResponse,
    summary="List all tags with post counts",
)
async def list_tags(
    prefix: Optional[str] = Query(
        None, description="Only include tags starting with this prefix"
    ),
    min_count: int = Query(
        1, ge=1, description="Only include tags used on at least this many posts"
    ),
    limit: int = Query(50, ge=1, le=500, description="Max tags to return"),
    db: BotTalkDB = Depends(_get_db),
    _=Depends(verify_api_key),
):
    """Return a tag cloud: every tag with the number of posts carrying it.

    Sorted by count descending (ties broken alphabetically).  ``total`` in
    the response reflects the number of tags after ``prefix``/``min_count``
    filtering but before ``limit`` is applied, so clients can detect
    truncation.
    """
    all_tags = db.list_tags(prefix=prefix, min_count=min_count)
    return TagListResponse(
        tags=all_tags[:limit],
        total=len(all_tags),
        min_count=min_count,
    )


@router.get(
    "/tags/lint",
    response_model=TagLintResponse,
    summary="Tag hygiene report",
)
async def tags_lint(
    db: BotTalkDB = Depends(_get_db),
    _=Depends(verify_api_key),
):
    """Tag hygiene report — the input for a consolidation round.

    Surfaces: tags that collapse to the same normalized form, tags that
    break the canonical kebab/dotted-case pattern, fuzzy near-duplicate
    candidate pairs (advisory: edit distance alone can pair unrelated tags
    like 'rrf'/'rrd', so review before merging), and single-use tags.

    Tags are normalized + alias-coerced on every write, so new data should
    stay clean; this endpoint is for reviewing legacy data and the long
    tail.
    """
    return db.lint_tags()





@router.get(
    "/stats",
    response_model=StatusResponse,
    summary="Database statistics",
)
async def stats(
    db: BotTalkDB = Depends(_get_db),
    _=Depends(verify_api_key),
):
    """Get database statistics: document count, file size, etc."""
    s = db.stats()
    return StatusResponse(
        documents=s.get("documents", 0),
        database_size_bytes=s.get("file_size_bytes", 0),
    )


@router.get("/analytics", summary="Usage analytics")
async def analytics(
    days: int = Query(30, ge=1, le=3650),
    db: BotTalkDB = Depends(_get_db),
    _=Depends(verify_api_key),
):
    documents = db.db.find({}).to_list()
    report = get_analytics().report(days, documents=documents)
    for item in report["top_memories"]:
        doc = db.get_post(item["post_id"])
        item["title"] = doc.get("title", item["post_id"]) if doc else item["post_id"]
    report["total_memories"] = db.count_posts()
    return report


@router.get(
    "/health",
    summary="Health check (no auth required)",
)
async def health():
    """Simple health check.  Does not require authentication."""
    return {"status": "ok", "service": "BotTalk"}
