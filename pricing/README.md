# Serein pricing

The independent user service serein-pricing runs on 127.0.0.1:8767. Serein exposes POST /prices with inspection_id, car and part, GET /prices/{inspection_id} for saved results and GET /prices/health for limits. The external key lives in ~/.config/serein/scrapegraph.key (0600). Rotate by replacing the file. Never put it in the UI or logs.

A search requires a retained finding in a completed Luna report, reliable panel assignment, high cross-model agreement and a known side for sided items. The car is entered by the operator. Only car and part search text goes to ScrapeGraphAI. No extra Luna request is made. Only allowlisted hosts and matching product titles are opened in sandboxed Playwright; scripts and subresources are disabled. Reject unavailable and historical prices. Toman amounts are normalized from explicit units only. The range guard rejects point estimates when the maximum is above 1.35 times the minimum. One offer is labeled separately. This is parts-only, not a repair or insurance estimate.

SQLite data/price-cache.sqlite3 reserves keys before external work. Four searches maximum over any 24 hours per server, three HTML results per search, no automatic retries. The same normalized model/part combination (including side) is reused across reports for 24 hours. Errors also count against the cap. History links do not trigger searches. The initial B30 example combines one ScrapeGraph result set with two additional merchant pages from manual web research on the server.

Offline checks from pricing/ use the sam Python environment with PYTHONPATH=. and tests/offline.py. tests/once.py and tests/seed.py were one-time setup tools, not recurring jobs.
