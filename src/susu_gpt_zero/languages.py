"""Language taxonomy for polyglot programming benchmarks and curriculum."""
LANGUAGES = {
    "python": {"display": "Python", "family": "general-purpose", "runner": "python"},
    "c": {"display": "C", "family": "systems", "runner": "gcc"},
    "cpp": {"display": "C++", "family": "systems", "runner": "g++"},
    "csharp": {"display": "C#", "family": "managed", "runner": "dotnet"},
    "java": {"display": "Java", "family": "managed", "runner": "javac"},
    "javascript": {"display": "JavaScript", "family": "web", "runner": "node"},
    "typescript": {"display": "TypeScript", "family": "web", "runner": "tsc"},
    "go": {"display": "Go", "family": "systems", "runner": "go"},
    "rust": {"display": "Rust", "family": "systems", "runner": "rustc"},
    "php": {"display": "PHP", "family": "web", "runner": "php"},
    "ruby": {"display": "Ruby", "family": "general-purpose", "runner": "ruby"},
    "swift": {"display": "Swift", "family": "mobile-systems", "runner": "swift"},
    "kotlin": {"display": "Kotlin", "family": "managed", "runner": "kotlinc"},
    "sql": {"display": "SQL", "family": "database", "runner": None},
    "bash": {"display": "Bash", "family": "shell", "runner": "bash"},
    "html_css": {"display": "HTML/CSS", "family": "web", "runner": None},
}
