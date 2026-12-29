FROM python:3.10
WORKDIR /srv
COPY bin/serein-api /usr/local/bin/serein-api
COPY adapter.py native_rules.py /srv/
ENTRYPOINT ["/usr/local/bin/serein-api"]
