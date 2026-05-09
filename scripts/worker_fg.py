import os
from urllib.parse import urlparse
from redis import Redis
from rq import Worker, Queue, Connection, defaults

# macOS fork safety (set before anything else uses ObjC)
os.environ.setdefault("OBJC_DISABLE_INITIALIZE_FORK_SAFETY", "YES")
os.environ.setdefault("PYTHONOPTIMIZE", "1")

redis_url = os.environ.get("REDIS_URL", "redis://127.0.0.1:6379/0")
defaults.REDIS_URL = redis_url

u = urlparse(redis_url)
db = int((u.path or "/0").split("/")[-1] or 0)
r = Redis(host=u.hostname, port=u.port, db=db, password=u.password)

print(f"[worker] Connecting to {redis_url}")
with Connection(r):
    q_names = ["scoring", "default"]
    print(f"[worker] Listening on queues: {q_names}")
    w = Worker(list(map(Queue, q_names)))
    w.work(with_scheduler=True)
