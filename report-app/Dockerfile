FROM node:24-bookworm-slim
WORKDIR /app
COPY . .
RUN node scripts/build.mjs && node scripts/validate-artifact.mjs && mkdir /data && chown node:node /data
USER node
ENV DATA_DIR=/data
CMD ["node", "standalone/server.mjs"]
