# syntax=docker/dockerfile:1
# From the repository root: docker build -f docker/Dockerfile -t tinyasr-stt .
FROM nginx:stable-alpine
WORKDIR /srv/tinyasr
COPY web/ web/
COPY models/ models/
COPY benchmark.html benchmark.svg LICENSE README.md ./

# TinyASR loads ../models/*.gz and performs decompression and inference in the browser.
# Keep .gz files as raw bytes and serve the WebAssembly binaries with the correct MIME type.
COPY <<'NGINX' /etc/nginx/nginx.conf
worker_processes 1;
pid /tmp/nginx.pid;
error_log /dev/stderr warn;
events { worker_connections 1024; }
http {
    access_log off;
    server_tokens off;
    sendfile on;
    gzip off;
    client_body_temp_path /tmp/client_body;
    proxy_temp_path /tmp/proxy;
    fastcgi_temp_path /tmp/fastcgi;
    uwsgi_temp_path /tmp/uwsgi;
    scgi_temp_path /tmp/scgi;
    types {
        text/html html;
        text/css css;
        application/javascript js;
        application/wasm wasm;
        application/octet-stream gz;
        image/svg+xml svg;
    }
    default_type application/octet-stream;
    server {
        listen 8080;
        root /srv/tinyasr;
        absolute_redirect off;
        add_header Cross-Origin-Opener-Policy same-origin always;
        add_header Cross-Origin-Embedder-Policy require-corp always;
        add_header Cross-Origin-Resource-Policy same-origin always;
        add_header X-Content-Type-Options nosniff always;
        location = / { return 302 /web/; }
        location = /livez { return 200 "ok"; }
        location = /readyz { try_files /web/index.html =503; }
        location / { try_files $uri $uri/ =404; }
    }
}
NGINX

USER 10001:10001
RUN set -eu; \
    test -s web/index.html; test -s web/sw.js; \
    for variant in tinyasr tinyasr-mt tinyasr-relaxed tinyasr-mt-relaxed; do test -s "web/$variant.wasm"; done; \
    for model in silero_vad.onnx tinylid.bin tinypar.tpar en-ru-uk.tzf hi-mr-ur.tzf ta-te-kn-ml.tzf; do test -s "models/$model.gz"; done; \
    for archive in models/*.gz; do gzip -t "$archive"; done; \
    nginx -t
EXPOSE 8080
ENTRYPOINT ["nginx", "-g", "daemon off;"]
