class ClAIM: # command line AI : Multi*
    def __init__(self, host='localhost', port=5001, log_dir='.', len_resp=256, debug=False):
        import json
        import time
        self.j = json
        self.t = time
        self.name = 'claim'
        self.host = host # -s
        self.port = port # -p
        self.max_polls = 21 # server state checked a few times before each request
        self.num_reqs = -1 # -l

        self.print_out = True # -Q
        self.sw_debug = debug # -d
        self.dir = log_dir # -D
        self.cfg_path = '' # -c
        self.ctx_path = '' # -o and -O, or default to next in seq
        self.error_path = '' # -e
        self.sse_path = ''
        self.ctx_file = None
        self.debug_file = None
        self.sse_file = None

        self.sys_prompt = None # -S
        self.start_ins = "Be we?"
        self.start_np = "AI to humanity:"
        self.stop_np = [ '</s>', '###' ] # override by config file or instruct prompt template

        self.headers = {"Content-Type": "application/json"}
        self.config = {'max_length': len_resp} # request payload will be this + images + prompt
        self.images = [] # local paths
        self.prompt = '' # context elements + gradual AI response


    def _p_er(self, *args, **kwargs):
        kwargs.setdefault('flush', True)
        ef = None
        if self.error_path:
            ef = open(self.error_path, 'a', encoding='utf-8')
        if not ef:
            import sys
            ef = sys.stderr
        print(*args, **kwargs, file=ef)

    def _debug(self, *args, **kwargs):
        if self.sw_debug:
            kwargs.setdefault('flush', True)
            print(self.port, *args, **kwargs, file=self.debug_file)

    def _print_raw(self, *args, **kwargs): # raw tokens without newline to stdout (or file)
        kwargs.setdefault('end', '')
        kwargs.setdefault('flush', True)
        print(*args, **kwargs)

    def _sse_out(self, *args, **kwargs):
        if not self.sse_file:
            return
        kwargs.setdefault('flush', True)
        print(*args, **kwargs, file=self.sse_file)


    # Find last file (or +1 if increase) of sequence in dir, return its full path.
    def path_seq_last(self, diry: str, base: str, ext: str, increase=False) -> str:
        import os
        import re
        numbers = []
        files = os.listdir(diry)
        pattern = re.compile(base + r'(\d+)')
        for filename in files:
            match = pattern.search(filename)
            if match:
                numbers.append(int(match.group(1)))
        num_file = 0
        if numbers:
            num_file = max(numbers)
            if increase:
                num_file += 1
        return diry + os.sep + base + str(num_file).zfill(4) + ext


    # Set config from given file or a minimal default set.
    def _set_config(self, filename = '', min_p=False) -> dict:
        try:
            with open(filename, 'r') as f:
                self._debug(f"read {filename} for existing config")
                self.config.update(self.j.load(f))
        except Exception as e:
            self._debug(f"no config from file due to {e}, use defaults")
            self._stop_seq()
            self.config.setdefault('trim_stop', True)
        if min_p:
            self.config['tfs'] = 1.0
            self.config['top_a'] = 0.0
            self.config['top_k'] = 0
            self.config['top_p'] = 1.0
            self.config['typical'] = 1.0
            self.config['min_p'] = 0.1


    def _save_config(self, filename: str):
        if not self.cfg_path:
            return
        try:
            with open(filename, 'x') as f:
                rc = dict(self.config)
                rc.pop('stop_sequence', None)
                self._debug(f"save configuration to {filename}")
                self.j.dump(rc, f, indent=4)
        except FileExistsError:
            pass
        except Exception as e:
            self._p_er(f"when opening config file for writing : {e}")


    def read_file_text(self, filename: str) -> str:
        ctx = ''
        try:
            with open(filename, 'r', encoding='utf-8') as f:
                ctx = f.read()
                self._debug(f"file {filename} with existing context")
        except FileNotFoundError:
            self._debug(f"file {filename} to be created for context")
        except Exception as e:
            self._p_er(f"file {filename} was going to be used for context, but: {e}")
        return ctx


    def open_file_a(self, filename: str):
        try:
            file = open(filename, 'a', encoding='utf-8')
            return file
        except Exception as e:
            self._p_er(f"when opening to append : {e}")


    # Parse and output tokens from streamed data of a single request.
    def _sse_from(self, resp) -> (int, int):
        num_tokens = 0
        stopping = 0 # AI generating end of turn?
        reason = ''
        # Three lines are read for each token:
        # 1. b'event: message\n'
        # 2. message body as JSON with token and reason
        # 3. \n on its own line
        while not stopping:
            line = resp.readline() # wait for token while model generates it
            if not line: # exit loop if previous token was already the last one
                self._debug("empty response, break") # maybe if server/model drops offline during gen
                break
            line = line.decode('utf-8').strip().lstrip('\n')
            if not line: # empty line comes last
                self._sse_out(f"{self.t.time():.3f} : {str(num_tokens).zfill(3)}")
            else:
                self._sse_out(line)
                event, data = line.split(':', maxsplit=1)
                if '{' in data: # seems to contain JSON data
                    try:
                        parsed_data = self.j.loads(data)
                        token = parsed_data.get('token')
                        num_tokens += 1
                        if self.print_out:
                            self._print_raw(token)
                        if self.ctx_file:
                            self._print_raw(token, file=self.ctx_file)
                        self.prompt += token
                        reason = parsed_data.get('finish_reason')
                        if reason == 'length':
                            resp_len = self._resp_length()
                            tole = resp_len >> 2 # 1-1/4=3/4 or more understood as full
                            if resp_len > tole and num_tokens < resp_len-tole:
                                # model wants to finish but not generating stop token?
                                stopping = True
                            break
                        if reason == 'stop':
                            stopping = 1
                            break
                        if reason != 'null':
                            self._debug(f"unusual reason to finish: {reason}")
                    except Exception as e:
                        self._p_er(f"when handling JSON data {data} : {e}")
        return (num_tokens, stopping)


    def _stop_seq(self, new_seq=[]):
        S = 'stop_sequence'
        if new_seq:
            self.config[S] = new_seq
        else:
            self.config.setdefault(S, self.stop_np)


    def _resp_length(self, new_len=-1) -> int:
        M = 'max_length'
        if new_len >= 0:
            self.config[M] = new_len
        return self.config[M]


    def _get_version(self, conn):
        VERSION_POI = '/api/extra/version'
        try:
            conn.request("GET", VERSION_POI)
            return self.j.loads(conn.getresponse().read().decode('utf-8'))
        except Exception as e:
            self._p_er(f"when getting version info from {VERSION_POI}: {e}")
        return {}

    def can_see(self, conn) -> bool:
        resp = self._get_version(conn)
        if 'vision' in resp and resp['vision']:
            return True
        return False


    def _get_str_tokens(self, conn, string: str) -> list:
        TOKEN_POI = '/api/extra/tokencount'
        try:
            data = self.j.dumps({'prompt': string}).encode('utf-8')
            conn.request('POST', TOKEN_POI, data, self.headers)
            return self.j.loads(conn.getresponse().read().decode('utf-8'))
        except Exception as e:
            self._p_er(f"when getting tokens from {TOKEN_POI}: {e}")
        return {}

    def _get_str_tokencount(self, conn, string: str) -> int:
        if len(string):
            resp = self._get_str_tokens(conn, string)
            if 'value' in resp:
                return int(resp['value'])
        return 0


    def _get_perf(self, conn) -> dict:
        PERF_POI = '/api/extra/perf'
        try:
            conn.request("GET", PERF_POI)
            resp = self.j.loads(conn.getresponse().read().decode('utf-8'))
            return resp
        except Exception as e:
            self._p_er(f"when getting perf info from {PERF_POI}: {e}")
        return {}

    def last_seed(self, conn) -> int:
        resp = self._get_perf(conn)
        if 'last_seed' in resp:
            return int(resp['last_seed'])
        return 0

    def is_idle(self, conn) -> bool:
        resp = self._get_perf(conn)
        if 'idle' in resp and resp['idle']:
            return True
        else:
            return False


    def _get_max_ctx(self, conn) -> int:
        MAX_CTX_POI = '/api/extra/true_max_context_length'
        try:
            conn.request("GET", MAX_CTX_POI)
            resp = self.j.loads(conn.getresponse().read().decode('utf-8'))
            if 'value' in resp and resp['value']:
                return int(resp['value'])
        except Exception as e:
            self._debug(f"when getting from {MAX_CTX_POI} : {e}")
        return 0


    def _get_model(self, conn) -> str:
        MODEL_POI = '/api/v1/model'
        conn.request("GET", MODEL_POI)
        resp = self.j.loads(conn.getresponse().read().decode('utf-8'))
        if 'result' in resp:
            return resp['result']


    # Prepare payload, post request and when successful, enter sse streamer.
    # return number of tokens and status
    def _req_once(self, conn) -> (int, int):
        STREAM_POI = '/api/extra/generate/stream'
        payload = dict(self.config)
        if self.prompt:
            payload['prompt'] = self.prompt
        if self.images:
            payload['images'] = []
            for i in self.images:
                payload['images'].append(self.b64_enc(i))
            self._debug(f"number of images: {len(payload['images'])}")
        try:
            conn.request('POST', STREAM_POI, self.j.dumps(payload), self.headers)
            response = conn.getresponse()
        except Exception as e:
            self._p_er(f"when making request for response stream at {self.host}:{self.port}{STREAM_POI} : {e}")
            return (0, -1)
        if response.status == 200:
            return self._sse_from(response)
        else:
            self._p_er(f"Establishing connection: status: {response.status} ; reason: {response.reason}")
        return (0, -1)


    def _prompt_default(self, ubeg=''):
        if self.sys_prompt:
            ubeg += self.sys_prompt + '\n'
        uend = ''
        self._stop_seq() # set default
        return (ubeg, uend)

    def _prompt_alpaca(self, ubeg=''):
        bot = '### Instruction:' # may work better alone than 'Input' as begin-of-turn?
        eot = '### Response:'
        if self.prompt:
            ubeg += '\n'
        ubeg += f"{bot}\n"
        if self.sys_prompt: # possible confusion if run with sys and then without
            ubeg += '\n' + self.sys_prompt
            ubeg += "\n### Input:"
        uend = f"\n{eot}\n"
        self._stop_seq([bot, eot])
        return (ubeg, uend)

    def _prompt_chatml(self, ubeg=''):
        bot = '<|im_start|>'
        eot = '<|im_end|>'
        if self.prompt:
            ubeg += eot + '\n'
        if self.sys_prompt:
            ubeg += f"{bot}system\n" + self.sys_prompt + eot
        ubeg += f"{bot}user\n"
        uend = f"\n{eot}\n{bot}assistant\n"
        self._stop_seq(['<|endoftext|>', bot, eot])
        return (ubeg, uend)

    def _prompt_deepseek(self, ubeg=''):
        bot = '<｜begin▁of▁sentence｜>' # BOS token
        eot = '<｜end▁of▁sentence｜>'
        if self.prompt:
            ubeg += eot
        if self.sys_prompt:
            ubeg += bot + self.sys_prompt + '\n\n'
        ubeg += f"User: "
        uend = f"\n\nAssistant:"
        self._stop_seq([bot, eot])
        return (ubeg, uend)

    def _prompt_gemma(self, ubeg=''):
        bot = '<start_of_turn>'
        eot = '<end_of_turn>'
        if self.prompt:
            ubeg += eot + '\n'
        if self.sys_prompt:
            ubeg += f"{bot}system\n{self.sys_prompt}\n"
        ubeg += f"{bot}user\n"
        uend = f"{eot}\n{bot}model\n"
        self._stop_seq(['<|endoftext|>', eot])
        return (ubeg, uend)

    def _prompt_llama_2(self, ubeg=''):
        bot = '[INST]'
        eot = '[/INST]'
        if self.prompt:
            ubeg += '\n'
        ubeg += bot
        if self.sys_prompt:
            ubeg += '<s>' + " <<SYS>>\n" + self.sys_prompt + "\n<</SYS>>\n"
        uend = f"{eot}\n"
        self._stop_seq([bot, eot, '</s>'])
        return (ubeg, uend)

    def _prompt_llama_3(self, ubeg=''):
        l3head = lambda who: f"<|start_header_id|>{who}<|end_header_id|>\n\n"
        bot = '<|begin_of_text|>' # BOS token
        eot = '<|eot_id|>'
        if self.prompt:
            ubeg += eot
        if self.sys_prompt:
            ubeg += bot + l3head('system') + self.sys_prompt + eot
        ubeg += l3head('user')
        uend = eot + l3head('assistant')
        self._stop_seq(['<|end_of_text|>', eot])
        return (ubeg, uend)

    def _prompt_phi_3(self, ubeg=''):
        bot = '<|start|>'
        eot = '<|end|>'
        if self.prompt:
            ubeg += eot + '\n'
        if self.sys_prompt:
            ubeg += self.sys_prompt + '\n'
        ubeg += f"{bot}user\n"
        uend = f"\n{eot}\n{bot}assistant\n"
        self._stop_seq(['<|endoftext|>', eot])
        return (ubeg, uend)

    def _prompt_zephyr(self, ubeg=''):
        bot = '<|user|>'
        eot = '<|endoftext|>'
        asst = '<|assistant|>'
        if self.prompt:
            ubeg += eot + '\n'
        if self.sys_prompt:
            ubeg += self.sys_prompt + '\n'
        ubeg += f"{bot}\n"
        uend = f"{eot}\n{asst}\n"
        self._stop_seq([eot])
        return (ubeg, uend)

    def _get_prompt_forms(self):
        return {
            "alpaca": self._prompt_alpaca,
            "chatml": self._prompt_chatml,
            "deepseek": self._prompt_deepseek,
            "gemma": self._prompt_gemma,
            "llama2": self._prompt_llama_2,
            "llama3": self._prompt_llama_3,
            "phi3": self._prompt_phi_3,
            "zephyr": self._prompt_zephyr,
        }

    # string is placed inside prompt "template" format
    def format_prompt(self, tmpl_name: str, string='') -> str:
        prompter = self._get_prompt_forms().get(tmpl_name, self._prompt_default)
        (ubeg, uend) = prompter()
        if string:
            return ubeg + string + uend
        return '' # empty prompt string: format tags not used but stop_sequence applies if args.t


    # Add all new prompt elements together, or use minimal defaults if there is no prompt (not counting args_a).
    def _cat_prompts(self, len_file_ctx: int, tmpl_name: str, prompt_c=[], args_T=False, stdin='', args_a='') -> str:
        addition = ''
        if prompt_c:
            addition += '\n'.join(prompt_c)
        if len(stdin):
            T = '\n```\n'
            if args_T:
                addition += T
            addition += stdin
            if args_T:
                addition += T
        if not len_file_ctx and not len(prompt_c) and not len(addition): # new start without any context
            if tmpl_name in self._get_prompt_forms():
                defa = self.start_ins
            else:
                defa = self.start_np
            addition += defa
        if args_a:
            addition += args_a
        return self.format_prompt(tmpl_name, addition)


    def get_args(self, def_cfg: str, def_ext: str, debug_path: str, sse_path: str, err_path: str) -> list:
        import argparse
        parser = argparse.ArgumentParser(description="Command-line AI, Multi* assembles context from optional elements in this order: 1. context file, 2. positional 'prompts', 3. stdin, 4. -a argument.")
        promptparsergroup = parser.add_argument_group('Context and prompt options')
        promptparsergroup.add_argument('prompts', nargs='*', help="each separate argument will appear on its own line in the request")
        promptparsergroup.add_argument('-a', type=str, help="append A after all other context elements")
        promptparsergroup.add_argument('-S', '--sys', type=str, help=f"system prompt, not used for some prompt templates")
        confparsergroup = parser.add_argument_group('Generation properties')
        confparsergroup.add_argument('-b', type=str, help="banned strings to remove from vocabulary, B is a word or a newline-separated string")
        confparsergroup.add_argument('-r', type=int, nargs='?', const=0, default=-1, help="recover last seed from server, or reuse your favorite; makes -R ineffective")
        confparsergroup.add_argument('-t', '--template', metavar='T', type=str, default='none', help=f"prompt template format, one of {list(self._get_prompt_forms())}")
        fileparsergroup = parser.add_argument_group('Filesystem related')
        fileparsergroup.add_argument('-d', '--dir', type=str, help=f"directory for files, default '{self.dir}'")
        fileparsergroup.add_argument('-c', '--cfg_file', type=str, nargs='?', const='', help=f"load/save named file with API properties, without file name use '{def_cfg}'")
        fileparsergroup.add_argument('-e', type=str, nargs='?', const='', help=f"print errors to file instead of stderr, without file name use '{err_path}'")
        fileparsergroup.add_argument('-i', type=str, help="image file(s) for vision, I is a single file path or a newline-separated string of file names")
        fileparsergroup.add_argument('-o', type=str, help=f"read and append prompt context in named file, this overrides -n and -O")
        fileparsergroup.add_argument('-O', type=str, help=f"set name for file sequence, the string '-<host>-<port>-0001{def_ext}' (auto-increased) will be added to this")
        flagparsergroup = parser.add_argument_group('Boolean flags of operation')
        flagparsergroup.add_argument('-D', '--debug', action='store_true', help=f"enable debug output to '{debug_path}'")
        flagparsergroup.add_argument('-E', '--events', action='store_true', help=f"enable logging of timestamped SSE data to '{sse_path}'")
        flagparsergroup.add_argument('-m', '--min_p',  action='store_true', help="use Min_P and disable other samplers")
        flagparsergroup.add_argument('-n', '--new',  action='store_true', help="create a new context file in sequence instead of continuing last one found")
        flagparsergroup.add_argument('-q', '--quiet_input', action='store_true', help="context and prompt not printed")
        flagparsergroup.add_argument('-Q', '--quiet_output', action='store_true', help="AI response not printed to stdout")
        flagparsergroup.add_argument('-R', action='store_true', help="revert to the API default of new seed for each request part, default is one seed per run") 
        flagparsergroup.add_argument('-T', action='store_true', help="triple-backtick template for any text read from stdin")
        connparsergroup = parser.add_argument_group('API connection')
        connparsergroup.add_argument('-l', '--loop', type=int, default=-1, help="limit number of requests to given number or until Ctrl-C (< -1), default is to fill context (=-1)")
        connparsergroup.add_argument('-p', '--port', type=int, default=self.port, help=f"port of API instance, default '{self.port}'")
        connparsergroup.add_argument('-s', '--host', type=str, default=self.host, help=f"server with API endpoint, default '{self.host}'")
        return parser.parse_args()


    def b64_enc(self, filename: str) -> str:
        import base64
        try:
            with open(filename, 'rb') as f:
                binary_content = f.read()
        except Exception as e:
            self._p_er(f"when opening file to base64 encode : {e}")
            return ''
        base64_encoding = base64.b64encode(binary_content)
        return base64_encoding.decode('utf-8')


    def _set_seed(self, set_to=-1, keep_1=False):
        S = 'sampler_seed'
        if set_to >= 0: # put 0 in the config for now, will be reset to seed of last gen
            self.config[S] = set_to
        elif not S in self.config or self.config[S] < 1: # not overwriting a configured seed
            if keep_1:
                self.config[S] = -1
            else:
                import random
                self.config[S] = random.randint(1, 999999)


    def _get_ctx_base(self, args_O=None) -> str:
        SEP = '-'
        PRE = ''
        if args_O:
            PRE = args_O + SEP
        return PRE + self.host + SEP + str(self.port) + SEP


    def _pathd(self, filename: str) -> str:
        import os
        if os.path.dirname(filename):
            return filename
        return os.path.join(self.dir, filename)


    def _get_stdin(self) -> str:
        import sys
        lines = ''
        if not sys.stdin.isatty():
            line = ' '
            while line:
                line = sys.stdin.readline()
                lines += line
        return lines


    def _check_dir(self, path: str) -> str:
        import os
        if not os.path.isdir(path):
            try:
                os.makedirs(path)
            except OSError as e:
                self._p_er(f"when creating directory {path} : {e}")
                raise e # this error is a reason to terminate
        return path


    # Get arguments as parsed by argparse and apply/keep for later.
    def _set_args(self):
        DEF_CFG = f"config-{self.name}.json"
        DEF_EXT = '.txt'
        DEF_DEBUG = f"{self.name}-debug{DEF_EXT}"
        DEF_ERR = f"{self.name}-error{DEF_EXT}"
        DEF_SSE = f"{self.name}-tokens{DEF_EXT}"
        args = self.get_args(DEF_CFG, DEF_EXT, DEF_DEBUG, DEF_SSE, DEF_ERR)

        if args.dir:
            self.dir = self._check_dir(args.dir)
        if args.e is None: # default to stderr
            pass
        elif args.e == '': # -e used without file name; default error file
            self.error_path = self._pathd(DEF_ERR)
        else: # given name of file
            self.error_path = self._pathd(args.e)

        self.host = args.host
        self.port = args.port
        # API instance port is echoed in debug prints
        if args.debug:
            self.sw_debug = True
            self.debug_file = self.open_file_a(self._pathd(DEF_DEBUG))
        if args.events:
            self.sse_path = self._pathd(DEF_SSE)
        self._debug(args)

        if args.o: # output file name
            self.ctx_path = self._pathd(args.o)
        else:
            self.ctx_path = self.path_seq_last(self.dir, self._get_ctx_base(args.O), DEF_EXT, args.new)

        # Putting together earlier context and the new pieces of prompt.
        file_ctx = self.read_file_text(self.ctx_path)
        self.sys_prompt = args.sys
        st_lines = self._get_stdin()
        self.prompt = file_ctx
        self.addition = self._cat_prompts(len(file_ctx), args.template, args.prompts, args.T, st_lines, args.a)
        self.prompt += self.addition # prompt is now ready for sending and appending

        if args.cfg_file is None: # `-c` not used; no config file
            pass # defaults to an empty string
        elif args.cfg_file == '': # `-c` used without file name; default config file
            self.cfg_path = self._pathd(DEF_CFG)
        else: # given name of config file
            self.cfg_path = self._pathd(args.cfg_file)
        self._debug(f"set config from {self.cfg_path}")
        self._set_config(self.cfg_path, args.min_p)

        if args.b: # explicit cmdline argument overrides config
            self.config['banned_tokens'] = args.b.splitlines()

        if args.i: # will be disabled later if server lacks vision, for now keep file names
            self.images = args.i.splitlines()

        self.num_reqs = args.loop

        if not args.quiet_input:
            self._print_raw(self.prompt)
        if args.quiet_output:
            self.print_out = False

        self._set_seed(args.r, args.R)


    def _get_conn(self):
        import http.client
        try:
            conn_dest = f"{self.host}:{self.port}"
            conn = http.client.HTTPConnection(conn_dest)
            self._debug(f"connection to {conn_dest} with {self._get_model(conn)}")
        except Exception as e:
            self._p_er(f"\nwhen connecting: {e}")
            return None
        return conn


    def _verify_config(self, conn):
        if not self.config['sampler_seed']:
            self._set_seed(self.last_seed(conn))
        if len(self.images) and not self.can_see(conn):
            self._debug("server does not support vision, removing images from request")
            self.images = []
        max_c = self._get_max_ctx(conn)
        ct = self._get_str_tokencount(conn, self.prompt)
        self._debug(f"context tokens: {ct} and free context size: {max_c - ct}")
        if self.num_reqs == -1 and self._resp_length(): # magical -1 turned into whatever fills context
            self.num_reqs = max(round((max_c - ct) / self._resp_length()), 1)
        self._debug(self.config)
        if self.num_reqs:
            if self.ctx_path:
                self.ctx_file = self.open_file_a(self.ctx_path)
                if self.ctx_file:
                    self._debug(f"file {self.ctx_path} opened for appending")
                    self._print_raw(self.addition, file=self.ctx_file)
                else: # file cannot be used
                    self.ctx_path = ''
            if self.sse_path:
                self.sse_file = self.open_file_a(self.sse_path)
                if self.sse_file:
                    self._debug(f"file {self.sse_path} opened for stream event output")
                    self.sse_path = '' # prevent retries of opening
        return self.num_reqs


    def prepare(self):
        times = 0
        self._set_args()
        conn = self._get_conn()
        if conn:
            times = self._verify_config(conn)
        return (conn, times)

    def loop(self, conn, times: int, retry_period=0.8) -> int:
        unl_txt = str(times) if times >= 0 else 'unlimited'
        self._debug(f"to request total of {unl_txt} * {self._resp_length()} tokens")
        stopping = 0
        while times and not stopping:
            polls = self.max_polls
            idle = False
            while not idle and polls > 0: # server takes a while to recover and may respond with 503 first.
                if self.is_idle(conn):
                    idle = True
                else:
                    self.t.sleep(retry_period)
                    polls -= 1
            times -= 1
            if idle:
                st = self.t.time()
                self._debug(f"at {st:.3f} request {self.num_reqs-times} / {unl_txt}")
                (num_tokens, stopping) = self._req_once(conn)
                et = self.t.time()
                stat_msg = 'finished.' if stopping > 0 else 'continue?'
                self._debug(f"at {et:.3f} response of {num_tokens} tokens after {et-st:.3f} seconds: {stat_msg}")
            else:
                self._debug(f"server busy, now have {times} requests to try")
        return stopping


    def main(self) -> int:
        ot = self.t.time()
        status = 0
        try:
            (conn, times) = self.prepare()
            retry_period = 0.085 if self.host == 'localhost' else 2.1
            status = self.loop(conn, times, retry_period)
            self._save_config(self.cfg_path) # no-op if file already exists
        except KeyboardInterrupt:
            self._debug("interrupted by Ctrl-C")
        except Exception as e:
            self._debug(f"exception through {self.name} main() : {e}")
            raise e
        at = self.t.time()
        self._debug(f"main {status} after {at-ot:.3f} seconds.\n")
        self._p_er('')
        return status


if __name__ == '__main__':
    c = ClAIM()
    c_status = c.main()
    exit(c_status)
