---
name: complex_recommendation
description: Multi-step playbook for hybrid, comparative, or multi-constraint movie queries requiring both structured SQL filtering and semantic plot matching.
triggers:
  - compare
  - versus
  - vs
  - similar to
  - movies like
  - blend of
  - both
---

# Complex Recommendation Skill

## When to Apply
Use when a user asks to compare directors/movies, combine strict metadata filters with thematic/plot similarity, or find movies similar to a reference title.

## Execution Workflow
1. **Decompose:** Separate hard constraints (director, genre, decade, minimum rating) from soft thematic traits (plot, tone, keywords).
2. **Anchor Lookup (if reference movie named):** Call `structured_search(title="<movie>")` to retrieve its exact overview and genres from the catalog.
3. **Hybrid Retrieval:**
   - Call `structured_search` for hard metadata constraints.
   - Call `semantic_search` using the thematic traits or reference plot summary.
4. **Synthesize & Rank:** Merge results by `movie_id`, exclude the reference movie itself, and rank by thematic fit + `vote_average`.

## Output Format
- Present a concise comparison or ranked top 2–3 list (unless the user requests a specific number).
- For each recommendation, cite **Title (Year)**, **Rating**, and explicitly explain both the **structured match** and the **thematic parallel**.
- Stay 100% grounded in tool outputs.
