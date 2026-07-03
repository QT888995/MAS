import json
from typing import Dict, List, Optional

def export_gephi_gexf(edges, nodes, path):
    with open(path, 'w') as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        f.write('<gexf xmlns="http://www.gexf.net/1.2draft" version="1.2">\n')
        f.write('  <graph defaultedgetype="undirected">\n')
        f.write('    <nodes>\n')
        for n in nodes:
            f.write(f'      <node id="{n["id"]}" label="{n.get("label",n["id"])}"/>\n')
        f.write('    </nodes>\n')
        f.write('    <edges>\n')
        for i, e in enumerate(edges):
            f.write(f'      <edge id="{i}" source="{e["source"]}" target="{e["target"]}" weight="{e.get("weight",1)}"/>\n')
        f.write('    </edges>\n')
        f.write('  </graph>\n')
        f.write('</gexf>\n')
