FROM python:3.10
WORKDIR /app
RUN --mount=type=bind,source=wheels,target=/wheels pip install --no-index --no-cache-dir /wheels/*.whl
COPY DejaVuSans-Bold.ttf assess.py diagnostics.py assessment_config.json prompt.txt settings.py bridge.py assessment ./
ENV HOME=/app OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
ENTRYPOINT ["python","-B","settings.py"]
