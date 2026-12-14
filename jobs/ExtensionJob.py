import os
from collections import OrderedDict
from jobs import BaseJob
from toolkit.extension import get_all_extensions_process_dict
from toolkit.paths import CONFIG_ROOT

class ExtensionJob(BaseJob):

    def __init__(self, config: OrderedDict):
        super().__init__(config)
        self.device = self.get_conf('device', 'cpu')
        raw_processes = self.config.get('process') if isinstance(self.config, dict) else None
        requested_uids = None
        if isinstance(raw_processes, list):
            uids = {p.get('type') for p in raw_processes if isinstance(p, dict) and p.get('type')}
            if uids:
                requested_uids = uids
        self.process_dict = get_all_extensions_process_dict(only_uids=requested_uids)
        self.load_processes(self.process_dict)

    def run(self):
        super().run()

        print("")
        print(f"Running  {len(self.process)} process{'' if len(self.process) == 1 else 'es'}")

        for process in self.process:
            process.run()
