# Implementation plan

Keep the existing resident worker, inference settings, SQLite comparisons and private MinIO queue. Reuse the comparison upload handler for the combined API. Keep private session and rendering routes and remove paid routes from the deployed router. Simplify the frontend to local comparisons. Wrap the installed Prometheus binary in Docker and mount existing TSDB data under the same runtime version. Preserve stored inspection and billing history.
