//! Edit the filter, sort order, grouping or text, then save.
struct Card<'a> {
    group: &'a str,
    title: &'a str,
}

pub fn render(input: &str) -> String {
    let mut cards: Vec<_> = input
        .lines()
        .filter_map(|line| {
            let (group, title) = line.split_once(':')?;
            Some(Card { group, title })
        })
        .collect();
    cards.sort_by_key(|card| card.title);
    let rows: Vec<_> = cards
        .iter()
        .map(|card| format!("{} · {}", card.group, card.title))
        .collect();
    format!("Inbox\t{}", rows.join(" | "))
}
