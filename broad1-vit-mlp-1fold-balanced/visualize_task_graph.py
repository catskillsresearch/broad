import luigi
from luigi.task_register import Register
from graphviz import Digraph

def visualize_task_graph(root_task, filename="task_graph"):
    """
    Visualizes the task graph of a Luigi workflow.
    """
    graph = Digraph(comment="Luigi Task Graph", format="png")
    visited = set()

    def add_to_graph(task):
        if task.task_id not in visited:
            visited.add(task.task_id)
            graph.node(task.task_id, label=task.__class__.__name__)
            for req in luigi.task.flatten(task.requires()):
                graph.edge(req.task_id, task.task_id)
                add_to_graph(req)
    
    add_to_graph(root_task)
    graph.render(filename, view=False)

def generate_mermaid_rules(root_task, filename="task_graph.mmd"):
    """
    Generates a Mermaid.js-compatible file representing the task graph of a Luigi workflow.
    """
    visited = set()
    lines = ["graph TD"]

    def add_to_graph(task):
        if task.task_id not in visited:
            visited.add(task.task_id)
            lines.append(f"    {task.task_id}[{task.__class__.__name__}]")
            for req in luigi.task.flatten(task.requires()):
                lines.append(f"    {req.task_id} --> {task.task_id}")
                add_to_graph(req)

    add_to_graph(root_task)

    # Write to the Mermaid.js file
    with open(filename, "w") as f:
        f.write("\n".join(lines))
        
    
