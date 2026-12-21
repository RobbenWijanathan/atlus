FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
RUN pip install --no-cache-dir torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir numpy scipy pandas networkx pyproj shapely scikit-learn matplotlib filelock catboost==1.2.10 eclipse-sumo==1.29.0 sumolib==1.29.0 osmium
RUN sed -i 's|http://deb.debian.org|https://deb.debian.org|g' /etc/apt/sources.list.d/debian.sources && apt-get update && apt-get install -y --no-install-recommends libexpat1 libatomic1 libgl1 libxext6 libxrender1 libgomp1
RUN pip install --no-cache-dir sumo-data==1.29.0 && sumo --version && netconvert --version
WORKDIR /lab/atlus-web
CMD ["python","bench.py"]
