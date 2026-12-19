FROM thesis-colab-cli:local
RUN python -m pip install --disable-pip-version-check --no-cache-dir keyrings.cryptfile==1.3.9 && python -m pip check
COPY secure_cli.py /opt/atlus/secure_cli.py
ENTRYPOINT ["python","-u","/opt/atlus/secure_cli.py"]
