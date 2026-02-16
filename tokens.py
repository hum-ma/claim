import json

class Toker:
    def __init__(self, h: str, p: str):
        self.host = h
        self.port = p

    def get_resp(self, prompt: str):
        TOKPOI = '/api/extra/tokencount'
        data = json.dumps({"prompt": prompt}).encode('utf-8')
        url = f'http://{self.host}:{self.port}{TOKPOI}'
        return self.call_post(url, data)

    def token_count(self, response) -> int:
        if 'value' in response:
            return response['value']
        return 0

    def token_ids(self, response) -> list:
        if 'ids' in response:
            return response['ids']
        return []

    def call_post(self, url: str, data: str):
        import urllib.request
        try:
            request = urllib.request.Request(
               url,
               headers = {'Content-Type': 'application/json'},
               data = data
            )
            response = urllib.request.urlopen(request)
        except Exception as e:
            print("post to", url, "error", e)
            exit(-1)
        return json.loads(response.read().decode('utf-8'))

if __name__ == '__main__':
    import argparse
    import sys

    user_input = ''
    if not sys.stdin.isatty():
        line = ' '
        while line:
            line = sys.stdin.readline()
            user_input += line
    parser = argparse.ArgumentParser()
    parser.add_argument('prompt', nargs='*', help="positional arguments concatenated; text to tokenize; added to stdin")
    parser.add_argument('-l', action='store_true', help=f"list all tokens")
    parser.add_argument('-s', type=str, default='localhost', help=f"server hosting Kobold API")
    parser.add_argument('-p', type=int, default=5001, help=f"port of API instance")
    args = parser.parse_args()
    t = Toker(args.s, args.p)
    user_input += ' '.join(args.prompt)
    response = t.get_resp(user_input)
    if args.l:
        print(t.token_ids(response))
    else:
        print(t.token_count(response))
