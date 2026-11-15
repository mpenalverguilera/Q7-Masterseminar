import requests, csv, time
Q = '("GUI agent" | "graphical user interface" | "web agent" | "web environment" | "computer-use agent" | "computer use agent" | "computer-using agent" | "desktop agent" | "browser agent" | "UI agent" | "app agent" | "OS agent" | "GUI automation" | "UI automation" | "web automation" | "web navigation" | "GUI navigation" | "robotic process automation" | RPA | "business process automation" | "workflow automation" | "software bot" | WebArena | VisualWebArena | OSWorld | Mind2Web | MiniWoB | AndroidWorld | "Windows Agent Arena" | WebShop) + (agent | "large language model" | LLM | LLMs | "language model" | "foundation model" | "vision-language" | "vision language model" | VLM | multimodal | "reinforcement learning") + (symbolic | "neuro-symbolic" | neurosymbolic | PDDL | "classical planning" | "automated planning" | "AI planning" | "planning domain" | "hierarchical task network" | HTN | "formal verification" | "formal method" | "model checking" | "temporal logic" | "runtime verification" | "runtime monitor" | "plan verification" | verifier | "cognitive architecture" | "belief-desire-intention" | BDI | "state machine" | "finite-state" | "transition graph" | "transition system" | "world model" | "tree search" | "Monte Carlo tree search" | MCTS | lookahead | "look-ahead")'
url = "https://api.semanticscholar.org/graph/v1/paper/search/bulk"
params = {"query": Q, "year": "2020-",
          "fields": "title,abstract,year,venue,authors,externalIds,citationCount,publicationTypes"}
rows, token = [], None
while True:
    if token: params["token"] = token
    r = requests.get(url, params=params, timeout=60); r.raise_for_status(); d = r.json()
    rows += d["data"]; token = d.get("token")
    print(len(rows), "of", d.get("total"))
    if not token: break
    time.sleep(3.5)
with open("s2_optionB_final.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["Authors", "Title", "Year", "Source title", "DOI", "Abstract", "Link"])
    for p in rows:
        ids = p.get("externalIds") or {}
        link = f"https://arxiv.org/abs/{ids['ArXiv']}" if ids.get("ArXiv") else ""
        w.writerow(["; ".join(a["name"] for a in p.get("authors") or []), p["title"], p.get("year"),
                    p.get("venue") or ("arXiv" if ids.get("ArXiv") else ""), ids.get("DOI", ""),
                    p.get("abstract") or "", link])