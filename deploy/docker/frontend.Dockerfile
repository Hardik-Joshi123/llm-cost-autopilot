FROM node:22.23.2-bookworm-slim@sha256:48e4b67d85f87bd551df43704e24d252f56cc5f8e9718841aace50f19948f0f9 AS builder
WORKDIR /build
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM nginx/nginx-unprivileged:1.30.8-alpine@sha256:6d0c064fead7c19190cfaefb10a39281936be40cf2420da36596c74b4ebd82fd
COPY --from=builder /build/dist/ /usr/share/nginx/html/
COPY deploy/docker/nginx/ /etc/nginx/autopilot/
USER 101:101
ENTRYPOINT ["/bin/sh", "/etc/nginx/autopilot/start.sh"]
CMD ["local"]
