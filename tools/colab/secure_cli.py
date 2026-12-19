"""Use the standard Google CLI with an encrypted, project-specific keyring."""
from pathlib import Path
from contextlib import nullcontext, redirect_stderr
import os
import runpy
import sys
import keyring
from keyrings.cryptfile.cryptfile import CryptFileKeyring


def main(action):
    os.umask(0o077)
    backend = CryptFileKeyring()
    backend.keyring_key = sys.stdin.readline().strip()
    keyring.set_keyring(backend)
    from colab_cli import auth
    from colab_cli.cli import app
    if keyring.get_keyring() is not backend:
        raise RuntimeError('Colab keyring changed')
    service = 'atlus-colab-self-test'
    marker = 'nonsecret persistence fixture'
    if action in ('write-test','read-test'):
        # Exercise the CLI's own threaded keyring functions in a separate namespace.
        auth.KEYRING_SERVICE_NAME = service
        auth.KEYRING_USERNAME = 'probe'
    if action == 'write-test':
        auth._save_token_to_keyring(marker)
        if marker.encode() in Path(backend.file_path).read_bytes():
            raise RuntimeError('Unexpected plaintext')
        print('Encrypted test written')
        return
    if action == 'read-test':
        if auth._get_token_from_keyring()!=marker:
            raise RuntimeError('Colab failed to read the nonsecret persistence test')
        print('Colab CLI recovered the encrypted test in a fresh container')
        return
    if keyring.get_password(service,'probe') != marker:
        raise RuntimeError('Missing encrypted persistence test. Run Test first.')
    def saved():
        return bool(keyring.get_password(auth.KEYRING_SERVICE_NAME,auth.KEYRING_USERNAME))
    if action == 'status':
        print('Saved authorization present' if saved() else 'No saved authorization')
        return
    if action == 'authorize':
        # Only this explicit mode may open the interactive CLI authorization flow.
        def read_code(prompt):
            print('ATLUS_LOCAL_AUTH_INPUT',flush=True)
            return sys.stdin.readline().strip()
        auth.input = read_code
    else:
        if not saved():
            raise SystemExit('No reusable Colab authorization. GPU not allocated.')
        def no_prompt(config):
            raise RuntimeError('Colab authorization unavailable. Stopping without interactive login.')
        auth._run_remote_flow = no_prompt

    if action in ('authorize','check'):
        # The CLI prints the Google URL on stderr. PowerShell reads stdout for
        # the code prompt, so keep both on that same ordered stream during login.
        with redirect_stderr(sys.stdout) if action == 'authorize' else nullcontext():
            result = app(args=['sessions'],standalone_mode=False)
        if result or not saved():
            raise RuntimeError('Colab did not persist sign-in')
        print('Colab accepted the saved authorization')
    elif action == 'usage':
        result = app(args=['usage'],standalone_mode=False)
        if result:
            raise RuntimeError('Colab usage query failed')
    elif action in ('release-r3','run-l4'):
        runpy.run_path('/opt/atlus/r3_runtime.py',run_name='__main__')
    elif action == 'run':
        runpy.run_path('/job/run.py',run_name='__main__')
    else:
        raise ValueError(action)


if __name__=='__main__':
    main(sys.argv[1])
