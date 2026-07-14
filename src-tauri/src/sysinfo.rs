/// Available physical memory in MB, via `vm_stat`. `None` if it can't be
/// determined (in which case callers should fail open — i.e. still attempt
/// GPU — rather than silently degrading performance when we simply couldn't
/// check).
///
/// Deliberately more than just "Pages free": macOS keeps spare RAM busy as
/// disk cache/speculative readahead rather than leaving it idle, so "free"
/// alone chronically undercounts what's actually available for a large
/// allocation (confirmed by comparison against `top`'s "unused" figure —
/// free+speculative+purgeable landed within ~150MB of it, free alone was off
/// by ~2.5GB). Speculative and purgeable pages are both reclaimed
/// essentially for free when something else needs the memory.
pub fn free_memory_mb() -> Option<u64> {
    let output = std::process::Command::new("vm_stat").output().ok()?;
    let text = String::from_utf8_lossy(&output.stdout);

    let page_size_bytes: u64 = text
        .lines()
        .next()?
        .split("page size of ")
        .nth(1)?
        .split(' ')
        .next()?
        .parse()
        .ok()?;

    let page_count = |label: &str| -> Option<u64> {
        text.lines()
            .find(|l| l.starts_with(label))?
            .split(':')
            .nth(1)?
            .trim()
            .trim_end_matches('.')
            .parse()
            .ok()
    };

    let free = page_count("Pages free:")?;
    let speculative = page_count("Pages speculative:").unwrap_or(0);
    let purgeable = page_count("Pages purgeable:").unwrap_or(0);

    Some((free + speculative + purgeable) * page_size_bytes / (1024 * 1024))
}

/// Memory macOS can reclaim for a large model without swapping heavily.
/// Unlike `free_memory_mb`, this includes inactive file-backed pages. It is
/// appropriate for choosing a *partial* LLM offload, not for all-or-nothing
/// Metal allocations where a stricter safety margin is useful.
pub fn available_memory_mb() -> Option<u64> {
    let output = std::process::Command::new("vm_stat").output().ok()?;
    let text = String::from_utf8_lossy(&output.stdout);
    let page_size_bytes: u64 = text
        .lines().next()?.split("page size of ").nth(1)?
        .split(' ').next()?.parse().ok()?;
    let pages = |label: &str| -> u64 {
        text.lines().find(|line| line.starts_with(label))
            .and_then(|line| line.split(':').nth(1))
            .and_then(|value| value.trim().trim_end_matches('.').parse().ok())
            .unwrap_or(0)
    };
    let reclaimable = pages("Pages free:")
        + pages("Pages inactive:")
        + pages("Pages speculative:")
        + pages("Pages purgeable:");
    Some(reclaimable * page_size_bytes / (1024 * 1024))
}
