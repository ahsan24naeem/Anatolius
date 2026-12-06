FROM docker.io/library/python:3.13-slim

WORKDIR /evidence
COPY index.html review.json ./
COPY live ./live
USER 65534:65534
EXPOSE 8080
CMD ["python", "-B", "-m", "http.server", "8080", "--bind", "0.0.0.0", "--directory", "/evidence"]
