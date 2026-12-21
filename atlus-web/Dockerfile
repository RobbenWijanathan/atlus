FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016 AS dependencies
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN sed -i 's|http://deb.debian.org|https://deb.debian.org|g' /etc/apt/sources.list.d/debian.sources && apt-get update && apt-get install -y --no-install-recommends libexpat1 libatomic1 libgl1 libxext6 libxrender1 libgomp1 && rm -rf /var/lib/apt/lists/*
COPY atlus-web/deploy/requirements-linux.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --no-deps torch==2.14.0+cpu --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r /tmp/requirements.txt && pip check && sumo --version && netconvert --version

FROM dependencies
WORKDIR /app/atlus-web
COPY src/atlus /app/src/atlus
COPY atlus-web/ ./
ENV ATLUS_PACKAGED=1 ATLUS_BIND=0.0.0.0 HOME=/tmp
USER 10001:10001
EXPOSE 8765
CMD ["python","server.py"]
