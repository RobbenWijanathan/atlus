"""Desktop launcher for the Windows research installation."""
import http.client
import os
from pathlib import Path
import socket
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import tkinter as tk
from tkinter import messagebox, ttk

HERE = Path(__file__).resolve().parent
OFFLINE = HERE / 'Atlus Offline.html'
IDENTITY = b'Atlus presentation launcher v1'
ready = threading.Event()
failed = threading.Event()


class Starting(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path == '/launcher':
            self.send_response(200)
            self.end_headers()
            self.wfile.write(IDENTITY)
            return
        self.send_response(503)
        self.send_header('Content-Type', 'text/html')
        self.end_headers()
        self.wfile.write(b'<meta http-equiv="refresh" content="2">Starting Atlus...')


class DesktopServer(ThreadingHTTPServer):
    # Windows can otherwise let a second listener steal some browser requests.
    allow_reuse_address = False

    def server_bind(self):
        if hasattr(socket, 'SO_EXCLUSIVEADDRUSE'):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def bind():
    for port in range(8781, 8801):
        try:
            return DesktopServer(('127.0.0.1', port), Starting), port
        except OSError:
            connection = http.client.HTTPConnection('127.0.0.1', port, timeout=.6)
            try:
                connection.request('GET', '/launcher')
                response = connection.getresponse()
                if response.status == 200 and response.read(len(IDENTITY)+1) == IDENTITY:
                    return None, port
            except (OSError, http.client.HTTPException):
                pass
            finally:
                connection.close()
    raise OSError('Ports 8781 through 8800 are busy.')


def load(httpd):
    try:
        import server
        if len(server.models) != 12:
            raise RuntimeError('Expected all twelve models')

        class Live(server.API):
            def do_GET(self):
                if self.path == '/launcher':
                    return self.send(IDENTITY, mime='text/plain')
                super().do_GET()

        httpd.RequestHandlerClass = Live
        ready.set()
    except Exception:
        traceback.print_exc()
        failed.set()


def main():
    os.chdir(HERE)
    root = tk.Tk()
    root.withdraw()
    root.title('Atlus Live')
    root.resizable(False, False)
    log = Path(os.environ['LOCALAPPDATA']) / 'Atlus' / 'launcher.log'
    try:
        httpd, port = bind()
        url = f'http://127.0.0.1:{port}/'
        if httpd is None:
            os.startfile(url)
            return
        log.parent.mkdir(parents=True, exist_ok=True)
        sys.stdout = sys.stderr = log.open('w', encoding='utf-8', buffering=1)
    except OSError as exc:
        if messagebox.askyesno('Atlus', f'{exc}\nOpen the offline copy instead?'):
            os.startfile(OFFLINE)
        return

    def open_live():
        try:
            os.startfile(url)
        except OSError:
            messagebox.showinfo('Atlus', f'Open {url} in your browser.')

    def stop():
        if ready.is_set():
            import server
            if server.state and not server.state.get('done'):
                messagebox.showinfo('Atlus', 'Wait for the comparison to finish before closing.')
                return
        root.destroy()

    panel = ttk.Frame(root, padding=20)
    panel.pack()
    title = ttk.Label(panel, text='Starting Atlus…', font=('Segoe UI', 15, 'bold'))
    title.pack(anchor='w')
    note = ttk.Label(panel, text='Loading the models. Your browser will open automatically.',
                     wraplength=370)
    note.pack(anchor='w', pady=(6, 18))
    live = ttk.Button(panel, text='Open live', command=open_live, state='disabled')
    live.pack(side='left')
    ttk.Button(panel, text='Open offline', command=lambda: os.startfile(OFFLINE)).pack(side='left', padx=10)
    ttk.Button(panel, text='Close', command=stop).pack(side='right')
    root.protocol('WM_DELETE_WINDOW', stop)

    def poll():
        if failed.is_set():
            httpd.shutdown()
            httpd.server_close()
            title.configure(text='Live could not start')
            note.configure(text=f'Use Open offline for recorded results. Details in {log}')
        elif ready.is_set():
            title.configure(text='Atlus is running')
            note.configure(text=f'{url}\nKeep this window minimized. Closing it stops Live.')
            live.configure(state='normal')
            root.iconify()
            if '--no-browser' not in sys.argv:
                open_live()
        else:
            root.after(100, poll)

    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    threading.Thread(target=load, args=(httpd,), daemon=True).start()
    root.deiconify()
    root.after(100, poll)
    root.mainloop()


if __name__ == '__main__':
    main()
