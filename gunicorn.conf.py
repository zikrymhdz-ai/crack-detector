# Gunicorn settings for the deployed copy.
#
# flask-sock needs a threaded worker: the default sync worker cannot hold a
# WebSocket open, so the VR client would connect and drop immediately. One
# worker keeps the segmentation model warm in memory and keeps SQLite simple.
import os

bind = f"0.0.0.0:{os.environ.get('PORT', '10000')}"
workers = 1
threads = 8
worker_class = "gthread"
timeout = 180          # CPU inference on a first (cold) capture can take seconds
graceful_timeout = 30
keepalive = 75
