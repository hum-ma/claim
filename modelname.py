class ModelNamer:
    def __init__(self, h, p):
        self.host = h
        self.port = p

    def split(self, modelstr, model_only=False):
        from os import path
        string = f"{modelstr['result']}"
        if model_only:
            pre,pos = path.split(string)
            return pos
        else:
            return string

    def call_get(self, url):
        import json
        import urllib.request
        try:
            request = urllib.request.Request(url)
            response = urllib.request.urlopen(request)
        except Exception as e:
            print("from", url, ":", e)
            exit(-1)
        return json.loads(response.read().decode('utf-8'))

    def get_name(self, model_only=False):
        MODELPOI = '/api/v1/model'
        url = f'http://{self.host}:{self.port}{MODELPOI}'
        response = self.call_get(url)
        return self.split(response, model_only)


    def get_max_ctx(self) -> int:
        MAX_CTX_POI = '/api/extra/true_max_context_length'
        url = f'http://{self.host}:{self.port}{MAX_CTX_POI}'
        resp = self.call_get(url)
        if 'value' in resp and resp['value']:
            return int(resp['value'])
        return 0

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('-c', action='store_true', help="show max context size")
    parser.add_argument('-n', action='store_true', help=f"split name and return only model without author")
    parser.add_argument('-s', type=str, default='localhost', help=f"server hosting Kobold API")
    parser.add_argument('-p', type=int, default=5001, help=f"port of API instance")
    args = parser.parse_args()
    m = ModelNamer(args.s, args.p)
    if args.c:
        print(m.get_max_ctx(), end=' ')
    model_name = m.get_name(args.n)
    print(model_name)
