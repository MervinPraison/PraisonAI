---
name: release-brief
description: Write a release brief from the project's strategy record and inventory. Use when the user asks for a release brief.
---

Write a release brief for this project.

1. Call read_project_source with "strategy.json", then with "inventory.json".
2. Use the product whose sku equals the strategy's focus_sku, and the strategy's playbook.
3. Reply with one JSON object and nothing else, using these fields:
   product_sku, product_name, playbook, owner, release_date, source_revision, missing_facts.
4. source_revision is the strategy's revision. Never invent a value: when a fact is
   absent from the sources, leave its field empty and list its name in missing_facts.
