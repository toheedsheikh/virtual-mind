import http.server
import urllib.parse
import sys

class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        query = urllib.parse.urlparse(self.path).query
        params = urllib.parse.parse_qs(query)
        if 'code' in params:
            print(f"CODE_CAPTURED:{params['code'][0]}")
            sys.stdout.flush()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"Auth code captured! You can close this window.")
        else:
            self.send_response(400)
            self.end_headers()
            self.wfile.write(b"No code found.")

if __name__ == '__main__':
    print("Listening on 8080...")
    sys.stdout.flush()
    server = http.server.HTTPServer(('127.0.0.1', 8080), Handler)
    server.handle_request()
