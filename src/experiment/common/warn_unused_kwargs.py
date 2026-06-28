def warn_unused_kwargs(name: str, kwargs: dict[str, object]) -> None:
    if kwargs:
        keys = ", ".join(sorted(kwargs))
        print(f"Warning: {name} got unused kwargs: {keys}")
