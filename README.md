# TopAssist Semantic Graph Rag

## Description
This repository contains the ontology (in OWL format) and the Python implementation required to
use a knowledge graph—derived from this ontology—within a Hybrid-Graph Retrieval-Augmented Generation (RAG) pipeline.
The provided components enable semantic graph retrieval through SPARQL-based reasoning, graph-path scoring,
and integration with dense vector search.

## Installation
To use the GraphRetrieverHybrid class, install the required dependencies:
- chromadb==1.0.15
- langchain-chroma==0.2.4
- langchain-core==1.0.5
- numpy==2.3.4
- SPARQLWrapper==2.0.0
If you intend to work with the ontology, any OWL-compatible editor (e.g., Protégé) can be used, though this is optional.

## Roadmap
Planned future developments include:
    - Integration with additional embedding models
    - Automated ontology validation and consistency checking
    - Extended evaluation tools for graph-path scoring


## License
For open source projects, say how it is licensed.

## Project status
The project is actively maintained.
If you are interested in becoming a contributor or maintainer, feel free to reach out!