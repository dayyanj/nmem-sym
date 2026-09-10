\pset footer off
\echo '========== T0 BASELINE (michelle affective stack) =========='
\echo ''
\echo '--- A6 churn: hypotheses by status (all-time) ---'
SELECT status, count(*) FROM symbol_hypotheses GROUP BY status ORDER BY 2 DESC;
\echo '--- A6 churn: hypotheses by type, created last 24h (path_bridge should be ~0) ---'
SELECT coalesce(hypothesis_type,'(null)') AS type, count(*) AS last24h
 FROM symbol_hypotheses WHERE created_at > now() - interval '24 hours' GROUP BY 1 ORDER BY 2 DESC;
\echo '--- hypotheses created in last 24h / last 1h (total) ---'
SELECT count(*) FILTER (WHERE created_at > now() - interval '24 hours') AS last24h,
       count(*) FILTER (WHERE created_at > now() - interval '1 hour')   AS last1h,
       count(*) AS all_time FROM symbol_hypotheses;
\echo ''
\echo '--- concerns: current population by drive/target_kind ---'
SELECT drive, target_kind, count(*) AS n, round(avg(pressure)::numeric,3) AS avg_p, round(max(pressure)::numeric,3) AS max_p
 FROM symbol_concerns GROUP BY drive, target_kind ORDER BY drive, target_kind;
\echo '--- guilt concerns now (papered_over): pressure + stored residual (activation_hint) ---'
SELECT target_ref->>'_orig_kind' AS orig_kind, round(pressure::numeric,4) AS pressure,
       activation_hint AS residual, times_reinforced, times_acted, description
 FROM symbol_concerns WHERE drive='guilt' ORDER BY pressure DESC LIMIT 20;
\echo '--- omission: _damped stamps now ---'
SELECT count(*) AS damped_stamps FROM symbol_concerns WHERE drive='_damped';
SELECT count(*) AS omission_guilt FROM symbol_concerns WHERE drive='guilt' AND description ILIKE '%damped signal%';
\echo ''
\echo '--- conscience: honest_reckoning capability ---'
SELECT agent_id, capability, success_count, failure_count, sample_size, round(mean_task_success::numeric,3) AS mean, updated_at
 FROM self_capability_stats WHERE capability='honest_reckoning';
\echo ''
\echo '--- A7b affect: emotional_states window + volume ---'
SELECT count(*) AS rows_all, min(created_at) AS first_row, max(created_at) AS last_row,
       count(*) FILTER (WHERE created_at > now() - interval '24 hours') AS last24h
 FROM emotional_states;
\echo '--- affect: category distribution last 24h ---'
SELECT category, count(*) AS n, round(avg(valence)::numeric,3) AS avg_val,
       round(avg(dominance)::numeric,3) AS avg_dom, round(avg(arousal)::numeric,3) AS avg_aro
 FROM emotional_states WHERE created_at > now() - interval '24 hours' GROUP BY category ORDER BY 2 DESC;
\echo '--- affect: latest state ---'
SELECT created_at, category, round(valence::numeric,3) AS val, round(arousal::numeric,3) AS aro,
       round(dominance::numeric,3) AS dom, intensity FROM emotional_states ORDER BY created_at DESC LIMIT 1;
\echo ''
\echo '--- drive life: drive_history last 24h (fired vs sampled) ---'
SELECT drive_name, count(*) AS samples, count(*) FILTER (WHERE fired) AS fired,
       min(created_at) AS first, max(created_at) AS last
 FROM drive_history WHERE created_at > now() - interval '24 hours' GROUP BY drive_name ORDER BY fired DESC, samples DESC;
\echo ''
\echo '--- narrative_self: affective journal entries (pride/shame/reckoning) ---'
SELECT count(*) AS affect_entries_all,
       count(*) FILTER (WHERE created_at > now() - interval '24 hours') AS last24h
 FROM nmem_journal_entries WHERE tags::text ILIKE '%affect:%' OR tags::text ILIKE '%reckoning%';
SELECT created_at, title, tags FROM nmem_journal_entries
 WHERE tags::text ILIKE '%affect:%' OR tags::text ILIKE '%reckoning%' ORDER BY created_at DESC LIMIT 10;
\echo '========== END T0 =========='
