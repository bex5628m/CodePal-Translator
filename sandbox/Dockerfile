# Ephemeral multi-language sandbox for CodePal code execution
FROM eclipse-temurin:21-jre-alpine

RUN apk add --no-cache python3 py3-pip openjdk21-jdk bash && \
    addgroup -g 1000 sandbox && \
    adduser -u 1000 -G sandbox -D -s /bin/bash sandbox && \
    mkdir -p /workspace /tmp && \
    chmod 777 /tmp

USER sandbox
WORKDIR /workspace

