# Local API quickstart

Open Swagger at http://192.168.10.10:8765/docs.

| Method and path | Use |
| --- | --- |
| GET /health | Check the inference service and GPU |
| GET /config | Read the model names, upload defaults and MinIO bucket |
| GET /monitoring | Read recent Prometheus metrics |
| POST /test-image | Validate a multipart file without inference |
| POST /car-part | Send a multipart file and set output=image for a marked JPEG |
| POST /car-damage | Send a multipart file and set output=image for a marked JPEG |
| POST /merge-car-damage-part | Run local detection and matching. Read the dashboard link, MinIO path and archive status from the reply. |

From a trusted owner workstation, call POST /merge-car-damage-part directly with Swagger or curl. Other permitted LAN clients use their existing comparison session and CSRF token. Open the returned dashboard through the comparison app. A queued archive returns HTTP 202 with a status link for polling.

The comparison route still uses its internal session, report and image endpoints. Swagger only lists the seven documented routes. Existing SQLite inspection data and the MinIO archive layout are preserved.
