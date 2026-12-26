# Local Serein API

## User scenarios

- A teammate opens Swagger, validates an uploaded photo and requests a parts or damage overlay.
- A teammate uploads a photo to the combined endpoint and opens the returned comparison link or follows the archive status until MinIO is ready.
- The operator views health, deployment configuration and metrics through the documented API.

## Requirements

- Document only health, config, monitoring, test-image, car-part, car-damage and merge-car-damage-part.
- Test-image validates JPEG, PNG or WebP without inference. Parts and damage accept a photo and return report JSON or a marked JPEG.
- Merge runs the existing local comparison pipeline and returns the inspection ID, dashboard link and MinIO archive location. Pending archives have a status link.
- Preserve the comparison screen and its existing masks and assignments. Keep its support routes out of Swagger. Retire the old /serein page, pricing endpoints and external Luna review.
- Run Prometheus in Docker with the existing 7-day retention and keep its listener private. Keep the existing MinIO layout and show its configuration without credentials.

## Acceptance

Verify the supplied inspection in a browser and compare a saved tile response. Test valid and invalid uploads, both JPEG overlay endpoints, a fresh combined archive, removed routes and Prometheus scrape target. Run the full suite and the required photo regressions.
