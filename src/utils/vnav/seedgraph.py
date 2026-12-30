"""Candidate seeds from a finished NAV. Never assume the sampler follows NAV links."""
from collections import defaultdict
from math import floor
from test import check, normalized


def components(edges):
    reverse = {k: set() for k in edges}
    for k, targets in edges.items():
        for t in targets:
            reverse[t].add(k)

    # Kosaraju, with explicit DFS frames even for long chains.
    seen, order = set(), []
    for start in edges:
        if start in seen:
            continue
        seen.add(start)
        stack = [(start,iter(edges[start]))]
        while stack:
            k, children = stack[-1]
            t = next(children,None)
            if t is None:
                order.append(k)
                stack.pop()
            elif t not in seen:
                seen.add(t)
                stack.append((t,iter(edges[t])))

    def flood(starts, adjacent):
        found = set(starts)
        todo = list(found)
        while todo:
            for t in adjacent(todo.pop()):
                if t not in found:
                    found.add(t)
                    todo.append(t)
        return found

    weak = 0
    seen.clear()
    for k in edges:
        if k not in seen:
            weak += 1
            seen.update(flood([k],lambda i: edges[i] | reverse[i]))
    owner, groups = {}, []
    for k in reversed(order):
        if k in owner:
            continue
        group = flood([k],lambda i: (t for t in reverse[i] if t not in owner))
        for i in group:
            owner[i] = len(groups)
        groups.append(group)
    incoming = {owner[t] for k in edges for t in edges[k] if owner[k]!=owner[t]}
    roots = [g for i,g in enumerate(groups) if i not in incoming]
    check(flood([min(g) for g in roots],edges.get)==set(edges), "unreachable area")
    return weak, len(groups), roots


def directed_edges(graph, ladders):
    edges = {k:{t for side in a.links for t in side} for k,a in graph.items()}
    for k,a in graph.items():
        for way,ids in enumerate(a.ladders):
            for lid in ids:
                ladder = ladders[lid]
                edges[k].add(ladder.base if way else ladder.forward)
        check(edges[k]<=graph.keys(), f"unknown target from {k}")
    return edges


def locate(area, x, y):
    """Bilinear foot height in the half-open area, or None outside."""
    left,top,right,bottom = area.bounds
    if not (left<=x<right and top<=y<bottom):
        return None
    u,v = (x-left)/(right-left),(y-top)/(bottom-top)
    nw,ne,se,sw = area.z
    return ((1-u)*nw+u*ne)*(1-v)+((1-u)*sw+u*se)*v


class Routes:
    """Directed reachability from a named, fixed floor (not a generation hint)."""
    width = 200

    def __init__(self, graph, ladders, anchor):
        self.graph = graph
        self.bins = defaultdict(list)
        for k,a in graph.items():
            x,y,r,b = (floor(v/self.width) for v in a.bounds)
            for i in range(x,r+1):
                for j in range(y,b+1):
                    self.bins[i,j].append(k)
        self.start = self.match(*anchor)
        self.reached = set()
        if self.start is None:
            return
        edges = directed_edges(graph,ladders)
        self.reached.add(self.start)
        todo = [self.start]
        while todo:
            for k in edges[todo.pop()]:
                if k not in self.reached:
                    self.reached.add(k)
                    todo.append(k)

    def match(self, x, y, z):
        found = None
        for k in self.bins.get((floor(x/self.width),floor(y/self.width)),()):
            h = locate(self.graph[k],x,y)
            if h is not None and abs(h-z)<=18:
                if found is not None:
                    return None
                found = k
        return found

    def compare(self, other):
        if self.start is None or other.start is None:
            return "no unique common anchor"
        common = lost = gained = 0
        for k,a in self.graph.items():
            x,y,r,b = a.bounds
            x,y = (x+r)/2,(y+b)/2
            j = other.match(x,y,sum(a.z)/4)
            if j is not None:
                common += 1
                lost += k in self.reached and j not in other.reached
                gained += k not in self.reached and j in other.reached
        return (f"reached {len(other.reached)}/{len(other.graph)}; "
                f"matched reference centres {common}/{len(self.graph)}, "
                f"lost/gained routes {lost}/{gained}")


def analyze(data):
    graph, ladders = {}, {}
    normalized(data,graph=graph,ladders=ladders,geometry_only=True)
    edges = directed_edges(graph,ladders)
    weak,n,roots = components(edges)
    def quality(k):
        a = graph[k]
        x,y,X,Y = a.bounds
        return (not (a.flags & 0x4000),min(X-x,Y-y),(X-x)*(Y-y),-k)
    reps = [max(g,key=quality) for g in sorted(roots,key=lambda g:(-len(g),min(g)))]
    return graph,weak,n,roots,reps


def report(names, read):
    # A falling fork needs two origins despite one weak component.
    check(components({1:{3},2:{3},3:set()})[:2]==(1,3), "fork decomposition")
    check(len(components({1:{3},2:{3},3:set()})[2])==2, "fork sources")
    check(len(components({1:{2},2:{1,3},3:set()})[2])==1, "cycle and drop")
    print("map areas weak strong sources singleton_sources")
    for name in names:
        graph,weak,n,roots,_ = analyze(read(name,1))
        print(name,len(graph),weak,n,len(roots),sum(len(g)==1 for g in roots))
