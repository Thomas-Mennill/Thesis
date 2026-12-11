from graphviz import Digraph

from project_paths import STALE_FILES_DIR

methodology_graph = Digraph("methodology", format="pdf")

methodology_graph.attr(
    "graph",
    rankdir="TB",
    fontname="Arial",
    fontsize="10",
    bgcolor="white",
    pad="0.2",
    nodesep="0.35",
    ranksep="0.5",
)

methodology_graph.attr(
    "node",
    shape="box",
    style="rounded",
    fontname="Arial",
    fontsize="10",
    color="#333333",
    penwidth="1.2",
    margin="0.12,0.08",
)

methodology_graph.attr(
    "edge",
    fontname="Arial",
    fontsize="9",
    color="#555555",
    arrowsize="0.7",
)


redefine_nodes = Digraph("methodology", format="pdf")

redefine_nodes.attr(
    "graph",
    rankdir="TB",
    fontname="Arial",
    fontsize="10",
    bgcolor="white",
    pad="0.2",
    nodesep="0.35",
    ranksep="0.5",
)

redefine_nodes.attr(
    "node",
    shape="box",
    style="rounded",
    fontname="Arial",
    fontsize="10",
    color="#333333",
    penwidth="1.2",
    margin="0.12,0.08",
)

redefine_nodes.attr(
    "edge",
    fontname="Arial",
    fontsize="9",
    color="#555555",
    arrowsize="0.7",
)

splitter = Digraph("methodology", format="pdf")

splitter.attr(
    "graph",
    rankdir="TB",
    fontname="Arial",
    fontsize="10",
    bgcolor="white",
    pad="0.2",
    nodesep="0.35",
    ranksep="0.5",
)
    
splitter.attr(
    "node",
    shape="box",
    style="rounded",
    fontname="Arial",
    fontsize="10",
    color="#333333",
    penwidth="1.2",
    margin="0.12,0.08",
)

splitter.attr(
    "edge",
    fontname="Arial",
    fontsize="9",
    color="#555555",
    arrowsize="0.7",
)

split_network = Digraph("methodology", format="pdf")

split_network.attr(
    "graph",
    rankdir="TB",
    fontname="Arial",
    fontsize="10",
    bgcolor="white",
    pad="0.2",
    nodesep="0.35",
    ranksep="0.5",
)

split_network.attr(
    "node",
    shape="box",
    style="rounded",
    fontname="Arial",
    fontsize="10",
    color="#333333",
    penwidth="1.2",
    margin="0.12,0.08",
)

split_network.attr(
    "edge",
    fontname="Arial",
    fontsize="9",
    color="#555555",
    arrowsize="0.7",
)

reassemble_network = Digraph("methodology", format="pdf")

reassemble_network.attr(
    "graph",
    rankdir="TB",
    fontname="Arial",
    fontsize="10",
    bgcolor="white",
    pad="0.2",
    nodesep="0.35",
    ranksep="0.5",
)

reassemble_network.attr(
    "node",
    shape="box",
    style="rounded",
    fontname="Arial",
    fontsize="10",
    color="#333333",
    penwidth="1.2",
    margin="0.12,0.08",
)

reassemble_network.attr(
    "edge",
    fontname="Arial",
    fontsize="9",
    color="#555555",
    arrowsize="0.7",
)

route_construction = Digraph("methodology", format="pdf")

route_construction.attr(
    "graph",
    rankdir="TB",
    fontname="Arial",
    fontsize="10",
    bgcolor="white",
    pad="0.2",
    nodesep="0.35",
    ranksep="0.5",
)

route_construction.attr(
    "node",
    shape="box",
    style="rounded",
    fontname="Arial",
    fontsize="10",
    color="#333333",
    penwidth="1.2",
    margin="0.12,0.08",
)

route_construction.attr(
    "edge",
    fontname="Arial",
    fontsize="9",
    color="#555555",
    arrowsize="0.7",
)


#Main graph
methodology_graph.node("ORM_Speeds", "Speed Limits", shape="ellipse")
methodology_graph.node("ORM_Platforms", "Platform Locations", shape="ellipse")
methodology_graph.node("ORM_Geometry", "Railway Geometry", shape="ellipse")
methodology_graph.node("ORM_Signals", "Signal Locations", shape="ellipse")
methodology_graph.node("ORM_Data", "Other railway data", shape="ellipse")
methodology_graph.node("Split_Network", "Split Network ", shape="square")

#Split Network into Sections
split_network.node("ORM_Speeds", "Speed Limits", shape="ellipse")
split_network.node("ORM_Platforms", "Platform Locations", shape="ellipse")
split_network.node("ORM_Geometry", "Railway Geometry", shape="ellipse")
split_network.node("ORM_Signals", "Signal Locations", shape="ellipse")
split_network.node("ORM_Data", "Other railway data", shape="ellipse")
split_network.node("ORM_Noise_Removal", "Remove unwanted data", shape="diamond")
split_network.node("ORM_Node_Redefinition", "Redefine nodes", shape="square")
split_network.node("ORM_ID_Definition", "Assign IDs", shape="diamond")
split_network.node("ORM_Node_Edge_Assignment", "Assign station membership", shape="diamond")
split_network.node("ORM_Splitting", "Split railway network", shape="diamond")
split_network.node("stations", "Station subgraphs", shape="ellipse")
split_network.node("sections", "Section subgraphs", shape="ellipse")

split_network.edge("ORM_Geometry", "ORM_Noise_Removal")
split_network.edge("ORM_Signals", "ORM_Noise_Removal")
split_network.edge("ORM_Data"   , "ORM_Noise_Removal")
split_network.edge("ORM_Noise_Removal", "ORM_Node_Redefinition")
split_network.edge("ORM_Platforms", "ORM_Node_Redefinition")
split_network.edge("ORM_Speeds", "ORM_Node_Redefinition")
split_network.edge("ORM_Node_Redefinition", "ORM_ID_Definition")
split_network.edge("ORM_ID_Definition", "ORM_Node_Edge_Assignment")
split_network.edge("ORM_Node_Edge_Assignment", "ORM_Splitting")
split_network.edge("ORM_Splitting", "stations")
split_network.edge("ORM_Splitting", "sections")

#Redefine Nodes sub-process
redefine_nodes.node("noiseless_data", "Preprocessed Data", shape="ellipse")
redefine_nodes.node("classify_nodes", "Classify Existing Railway Nodes", shape="diamond")
redefine_nodes.node("find_platform_edges", "Find platform edges", shape="diamond")
redefine_nodes.node("find_run_through_edges", "Find the ends of run-through tracks", shape="diamond")
redefine_nodes.node("remove_extra_nodes", "Remove extra nodes", shape="diamond")
redefine_nodes.node("redefined_nodes", "Redefined Railway Nodes", shape="ellipse")
redefine_nodes.edge("noiseless_data", "classify_nodes")
redefine_nodes.edge("classify_nodes", "find_platform_edges")
redefine_nodes.edge("find_platform_edges", "find_run_through_edges")
redefine_nodes.edge("find_run_through_edges", "remove_extra_nodes")
redefine_nodes.edge("remove_extra_nodes", "redefined_nodes")


#Reassemble Network
methodology_graph.node("ORM_Reassembly", "Reassemble the desired railway network", shape="diamond")
methodology_graph.node("reassembled_network", "Reassembled Railway Network", shape="ellipse")


methodology_graph.node("running_time_calculator", "Minimum Running Time Calculator", shape="diamond")
methodology_graph.node("optimization_constraints", "Optimization Constraints", shape="ellipse")
methodology_graph.node("running_time_results", "Minimum Running Times", shape="ellipse")
methodology_graph.node("optimization_constraints", "Optimization Constraints", shape="ellipse")
methodology_graph.node("optimization_model", "Optimization Model", shape="diamond")
methodology_graph.node("optimized_timetable", "Optimized Timetable", shape="ellipse")



methodology_graph.edge("running_time_calculator", "running_time_results")
methodology_graph.edge("running_time_results", "optimization_model")
methodology_graph.edge("optimization_constraints", "optimization_model")
methodology_graph.edge("optimization_model", "optimized_timetable")

STALE_FILES_DIR.mkdir(parents=True, exist_ok=True)
methodology_graph.render(
    str(STALE_FILES_DIR / "methodology_flowchart"),
    cleanup=True,
)