"""
Sensory context injection for nmem-sym.

When enabled (NMEM_SYM_SENSORY_CONTEXT=1 + NMEM_SYM_SENSORY_DB_DSN set),
this module enriches symbol node activations with sensory descriptions
from nmem-sym-sensor's grounded clusters.

This is a read-only, opt-in, zero-coupling module:
- It queries the sensory_memory DB directly (no nmem-sym-sensor import)
- It never writes to either database
- If the sensory DB is unavailable, it returns None silently
- All configuration via environment variables
"""
import logging
from typing import Optional

import asyncpg

from nmem_sym import config

log = logging.getLogger(__name__)

_pool: Optional[asyncpg.Pool] = None
_connect_attempted = False


async def _get_pool() -> Optional[asyncpg.Pool]:
    """Lazy-connect to sensory DB. Returns None if unavailable."""
    global _pool, _connect_attempted

    if _pool is not None:
        return _pool

    if _connect_attempted:
        return None  # already failed, don't retry every call

    if not config.settings.sensory_db_dsn or not config.settings.sensory_context_enabled:
        return None

    _connect_attempted = True
    try:
        _pool = await asyncpg.create_pool(config.settings.sensory_db_dsn, min_size=1, max_size=2)
        log.info("Sensory context: connected to %s",
                 config.settings.sensory_db_dsn.split("@")[1] if "@" in config.settings.sensory_db_dsn else "sensory DB")
        return _pool
    except Exception as e:
        log.warning("Sensory context: DB unavailable (%s), disabling", e)
        return None


async def close():
    """Cleanup on shutdown."""
    global _pool
    if _pool:
        await _pool.close()
        _pool = None


async def get_sensory_context(symbol_node_id: int) -> Optional[str]:
    """
    Get sensory context for a symbol node.

    Returns a formatted description of what the concept looks/sounds like,
    or None if no sensory grounding exists.

    This is a direct SQL query — no import dependency on nmem-sym-sensor.
    The query mirrors augment_symbol_query() from nmem-sym-sensor's bridge.py.
    """
    pool = await _get_pool()
    if not pool:
        return None

    try:
        async with pool.acquire() as conn:
            cluster = await conn.fetchrow(
                """
                SELECT c.id, c.modality, c.grounded_label, c.coherence,
                       c.member_count, c.total_observations
                FROM sensory_clusters c
                WHERE c.grounded_symbol_id = $1
                  AND c.cluster_type = 'grounded'
                ORDER BY c.grounding_confidence DESC
                LIMIT 1
                """,
                symbol_node_id,
            )

            if not cluster:
                return None

            members = await conn.fetch(
                """
                SELECT n.label, n.node_type, cm.role
                FROM sensory_cluster_members cm
                JOIN sensory_nodes n ON n.id = cm.node_id
                WHERE cm.cluster_id = $1
                ORDER BY cm.role DESC, n.groundedness DESC
                LIMIT 8
                """,
                cluster["id"],
            )

            if not members:
                return None

            lines = [f"Sensory context for '{cluster['grounded_label']}':"]
            for m in members:
                prefix = "(prototype) " if m["role"] == "prototype" else ""
                lines.append(f"  {prefix}{m['node_type']}: {m['label']}")

            lines.append(
                f"  [{cluster['modality']}, {cluster['total_observations']} observations, "
                f"coherence={cluster['coherence']:.2f}]"
            )

            return "\n".join(lines)

    except Exception as e:
        log.debug("Sensory context lookup failed for node %d: %s", symbol_node_id, e)
        return None
