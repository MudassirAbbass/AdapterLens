FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOST=0.0.0.0 PORT=8080 SECURE_COOKIES=1 DATA_DIR=/srv/sessions
WORKDIR /srv
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 ca-certificates && apt-get clean && useradd -u 10001 -m runner && mkdir /srv/sessions && chown runner /srv/sessions
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY projects.json prepare.py ./
RUN python prepare.py
COPY gateway.py worker.py index.html ./
USER runner
EXPOSE 8080
CMD ["python", "gateway.py"]
