---
name: box_office_roi
description: Domain rules and deterministic ROI aggregation playbook for box office, budget, revenue, and profitability queries.
triggers:
  - roi
  - return on budget
  - box office
  - profitable
  - profitability
  - budget
  - revenue
---

# Box Office ROI Analysis Skill

## When to Apply
Use whenever the user asks about return on budget (ROI), profitability, box office performance, budgets, or revenues across directors, genres, or years.

## Mandatory Domain Rules
1. **Use `box_office_stats` for all math:** Call `box_office_stats(year_from=..., year_to=..., group_by=..., min_films=3, genres=...)`. Never calculate ROI, medians, or averages yourself.
2. **Exclude unknown figures & report `excluded_count`:** Budget or revenue of `0` or `NULL` means unknown; `box_office_stats` excludes them automatically. Always state how many films were excluded (`excluded_count`).
3. **Report BOTH Median and Mean ROI:** `ROI = revenue / budget`. Present both `median_roi` and `mean_roi` per ranked group (and explain when a single breakout hit pulls the mean above the median).
4. **Minimum Film Threshold:** Require at least `3` films (`min_films=3` default) to rank a director/group unless the user asks for a different threshold.
5. **Nominal USD Caveat:** Explicitly state that figures are **nominal US dollars (not adjusted for inflation)**.
6. **Strict Grounding:** Only explain the numbers returned by `box_office_stats`; do not invent budget or revenue numbers.
