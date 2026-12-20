# AI research lab

This deployment branch serves 11 model studies on one low-memory Python web service. The main branches remain independent. [projects.json](projects.json) lists each upstream repository and its exact Git commit. Update those pins to release a new version.

## Build

Select this branch as the Railway service source and build from its root. The Dockerfile installs the runtime, assembles the individual apps and verifies every dataset and model download against the SHA-256 recorded by each app. The service listens on the injected PORT and has a health endpoint at /healthz. Generate a public domain after the first successful deployment.

For a local check with Python 3.12 use a clean virtual environment in this directory.

~~~sh
python -m pip install -r requirements.txt
python prepare.py
python verify.py
~~~

Run python gateway.py with HOST=127.0.0.1 and SECURE_COOKIES=0 only for local HTTP testing. For hosted use keep secure cookies enabled and use HTTPS.

## Application paths

- [AdapterLens](https://github.com/MudassirAbbass/AdapterLens) at /adapterlens/
- [Chest-XRay-Feedback](https://github.com/MudassirAbbass/Chest-XRay-Feedback) at /chest-xray-feedback/
- [RAG-Knowledge-Assistant](https://github.com/MudassirAbbass/RAG-Knowledge-Assistant) at /rag-knowledge-assistant/
- [VisionQueue-Inspection-Lab](https://github.com/MudassirAbbass/VisionQueue-Inspection-Lab) at /visionqueue-inspection-lab/
- [PromptTrace-Evaluator](https://github.com/MudassirAbbass/PromptTrace-Evaluator) at /prompttrace-evaluator/
- [Document-Radar](https://github.com/MudassirAbbass/Document-Radar) at /document-radar/
- [EdgeVision-Benchmark](https://github.com/MudassirAbbass/EdgeVision-Benchmark) at /edgevision-benchmark/
- [Adapter-Delta-Map](https://github.com/MudassirAbbass/Adapter-Delta-Map) at /adapter-delta-map/
- [Reply-Policy-Engine](https://github.com/MudassirAbbass/Reply-Policy-Engine) at /reply-policy-engine/
- [Evidence-Router](https://github.com/MudassirAbbass/Evidence-Router) at /evidence-router/
- [Model-Card-Studio](https://github.com/MudassirAbbass/Model-Card-Studio) at /model-card-studio/

## Operational limits

Public study mode disables custom file uploads and the private workspace. Each app has a separate SQLite catalog and a path-scoped session cookie. A shared gate limits inference to one task at a time. Workers exit after each request to release model memory. Sessions live on ephemeral storage and may disappear with a restart or deploy. Export any results you want to keep. Avoid personal or confidential inputs. The chest X-ray visualization is for research only.

See the individual repositories for data provenance, model details, licences, optional engines and private workspace setup.
