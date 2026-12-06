# Docker

docker/Dockerfile: multi-stage image, see the header of the file. Stages: base (Python, PyTorch,
requirements-model.txt) -> trainer (runs a training module); base -> serving_base (the API without a
model) -> serving (the API with the exported model built in: the image the CD deploys to Cloud Run).
docker/docker-compose.yml: trainer runs the model pipeline, then serving starts on :8080 with the
model it exported (course Docker_Labs/Lab2 pattern). Profile "gpu": service backbones trains the
image backbones.
docker-compose.yml at the repository root: the local stack (API, Prometheus, Grafana) plus the
trainers on demand; see monitoring/README.md.
