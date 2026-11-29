def usable_space(state, candidates, ceiling):
    """Оценивает в C++ интеграл максимальной свободной площади сечений после каждой постановки."""
    return state.macs(candidates, ceiling)
