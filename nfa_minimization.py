"""
Aggregation-Based Minimization of a Finite-State Automaton (NFA)
(coarsest bisimulation quotient)

Input order:
1) Number of states
2) State names separated by spaces
3) Alphabet symbols separated by spaces
4) Initial states separated by spaces
5) Final states separated by spaces (may be empty)
6) For every state and symbol: destination states separated by commas,
   or - if there is no transition.

Example input (one line per prompt):
3
q0 q1 q2
a
q0
q1 q2
q1,q2      <- delta(q0, a)
q1         <- delta(q1, a)
q2         <- delta(q2, a)

Expected result: B1 = {q0}, B2 = {q1, q2}
"""


def read_names(prompt, allowed):
    """Read a set of state names, repeating until all of them are declared."""
    while True:
        names = input(prompt).split()
        if all(name in allowed for name in names):
            return set(names)
        print("Error: enter only names that were declared.")


def largest_bisimulation(states, alphabet, transitions, finals):
    """
    Return the set of all bisimilar pairs (p, q).

    Start with every pair that agrees on final/non-final status, then remove
    pairs whose transitions cannot be matched, until nothing changes.
    """
    related = {
        (p, q)
        for p in states
        for q in states
        if (p in finals) == (q in finals)
    }

    def matches(p, q, symbol):
        """Every move of p is matched by a move of q into a related state."""
        return all(
            any((p_next, q_next) in related
                for q_next in transitions[q][symbol])
            for p_next in transitions[p][symbol]
        )

    changed = True
    while changed:
        changed = False
        for p, q in list(related):
            if (p, q) not in related:
                continue
            if not all(matches(p, q, a) and matches(q, p, a)
                       for a in alphabet):
                related.discard((p, q))
                related.discard((q, p))
                changed = True

    return related


def aggregation_minimize(states, alphabet, transitions, initial, finals):
    """
    Start with singleton blocks and aggregate (merge) the blocks of
    bisimilar states. Then build the quotient automaton.
    """
    partition = [{state} for state in states]
    print("\nInitial partition (singletons):")
    print_partition(partition)

    related = largest_bisimulation(states, alphabet, transitions, finals)

    step = 1
    i = 0
    while i < len(partition):
        j = i + 1
        while j < len(partition):
            p = next(iter(partition[i]))
            q = next(iter(partition[j]))
            if (p, q) in related:
                partition[i] |= partition.pop(j)
                print(f"\nAggregation step {step}:")
                print_partition(partition)
                step += 1
            else:
                j += 1
        i += 1

    names = [f"B{i}" for i in range(1, len(partition) + 1)]
    block_of = {
        state: names[index]
        for index, block in enumerate(partition)
        for state in block
    }

    minimized = {
        "states": names,
        "initial": {block_of[s] for s in initial},
        "final": {block_of[s] for s in finals},
        "transitions": {
            name: {symbol: set() for symbol in alphabet} for name in names
        },
        "partition": partition,
    }

    for state in states:
        for symbol in alphabet:
            for target in transitions[state][symbol]:
                minimized["transitions"][block_of[state]][symbol].add(
                    block_of[target])

    return minimized


def print_partition(partition):
    for index, block in enumerate(partition, start=1):
        print(f"  B{index} = {{{', '.join(sorted(block))}}}")


def print_automaton(automaton, alphabet):
    def ordered(names):
        return [s for s in automaton["states"] if s in names]

    print("\n========== MINIMIZED AUTOMATON ==========")
    print("Blocks:")
    print_partition(automaton["partition"])
    print("States:", ", ".join(automaton["states"]))
    print("Initial states:",
          ", ".join(ordered(automaton["initial"])) or "None")
    print("Final states:", ", ".join(ordered(automaton["final"])) or "None")
    print("Transitions:")
    for state in automaton["states"]:
        for symbol in alphabet:
            targets = ordered(automaton["transitions"][state][symbol])
            print(f"  {state} --{symbol}--> {', '.join(targets) or '∅'}")


def main():
    print("AGGREGATION-BASED NFA MINIMIZATION")
    print("---------------------------------")

    try:
        number = int(input("Enter number of states: "))
        if number <= 0:
            raise ValueError
    except ValueError:
        print("Invalid number of states.")
        return

    states = input("Enter state names separated by spaces: ").split()
    if len(states) != number or len(set(states)) != number:
        print("Error: you must enter exactly", number,
              "different state names.")
        return

    alphabet = input("Enter alphabet symbols separated by spaces: ").split()
    if not alphabet or len(set(alphabet)) != len(alphabet):
        print("Error: alphabet must contain unique symbols.")
        return

    initial = read_names("Enter initial state(s): ", set(states))
    if not initial:
        print("Error: at least one initial state is required.")
        return

    finals = read_names("Enter final state(s): ", set(states))

    transitions = {state: {} for state in states}

    print("\nEnter destinations separated by commas, or - for no transition.")
    for state in states:
        for symbol in alphabet:
            while True:
                raw = input(f"  δ({state}, {symbol}) = ").strip()
                destinations = {
                    x.strip() for x in raw.split(",")
                    if x.strip() not in ("", "-")
                }
                unknown = destinations - set(states)
                if not unknown:
                    break
                print("Error: unknown destination(s):",
                      ", ".join(sorted(unknown)))
            transitions[state][symbol] = destinations

    result = aggregation_minimize(
        states, alphabet, transitions, initial, finals
    )
    print_automaton(result, alphabet)

    print("\nOriginal number of states:", len(states))
    print("Number of states after aggregation:", len(result["states"]))
    print("Number of states merged:", len(states) - len(result["states"]))
    print("\nNote: for NFAs, this computes the coarsest bisimulation quotient.")
    print("It is not guaranteed to be the globally smallest NFA.")


if __name__ == "__main__":
    main()
