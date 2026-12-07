use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use crate::frontmatter::{dump_entry, fm_get_str, fm_is_true, parse_entry, FmValue};
use crate::util::{sorted_md_files, SimpleDate};

fn unique_archive_dest(archive_dir: &Path, name: &str, today: SimpleDate) -> PathBuf {
    let dest = archive_dir.join(name);
    if !dest.exists() {
        return dest;
    }
    let p = Path::new(name);
    let stem = p.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    let suffix = p.extension().map(|e| format!(".{}", e.to_string_lossy())).unwrap_or_default();
    let mut candidate = archive_dir.join(format!("{}-{}{}", stem, today.to_iso(), suffix));
    let mut n = 2usize;
    while candidate.exists() {
        candidate = archive_dir.join(format!("{}-{}-{}{}", stem, today.to_iso(), n, suffix));
        n += 1;
    }
    candidate
}

fn prune_related(entries_dir: &Path, archived_ids: &HashSet<String>, dry_run: bool) -> Vec<String> {
    let mut pruned = Vec::new();
    if archived_ids.is_empty() {
        return pruned;
    }
    for path in sorted_md_files(entries_dir) {
        let text = fs::read_to_string(&path).unwrap_or_default();
        let (mut fm, body) = parse_entry(&text);
        if fm_is_true(&fm, "locked") {
            continue;
        }
        let new_rel = match fm.get("related") {
            Some(FmValue::List(rel)) => {
                let filtered: Vec<String> = rel.iter().filter(|r| !archived_ids.contains(*r)).cloned().collect();
                if filtered.len() == rel.len() {
                    continue;
                }
                filtered
            }
            _ => continue,
        };
        let fname = path.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
        pruned.push(fname);
        if !dry_run {
            fm.insert("related".to_string(), FmValue::List(new_rel));
            let _ = fs::write(&path, dump_entry(&fm, &body));
        }
    }
    pruned
}

pub fn run(args: &[String]) -> i32 {
    let mut repo: Option<String> = None;
    let mut today_arg: Option<String> = None;
    let mut dry_run = false;
    let mut defer_distill_days: i64 = 0;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--today" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --today needs YYYY-MM-DD");
                    return 2;
                }
                today_arg = Some(args[i].clone());
            }
            "--dry-run" => dry_run = true,
            "--defer-distill-days" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --defer-distill-days requires an int");
                    return 2;
                }
                match args[i].parse::<i64>() {
                    Ok(v) => defer_distill_days = v,
                    Err(_) => {
                        eprintln!("error: invalid --defer-distill-days '{}'", args[i]);
                        return 2;
                    }
                }
            }
            "-h" | "--help" => {
                println!("usage: neveremem decay <memory-repo> [--today YYYY-MM-DD] [--dry-run] [--defer-distill-days N]");
                return 0;
            }
            s if s.starts_with('-') => {
                eprintln!("error: unrecognized argument: {}", s);
                return 2;
            }
            s => {
                if repo.is_none() {
                    repo = Some(s.to_string());
                } else {
                    eprintln!("error: unexpected argument: {}", s);
                    return 2;
                }
            }
        }
        i += 1;
    }

    let repo = match repo {
        Some(r) => r,
        None => {
            eprintln!("error: missing required argument <repo>");
            return 2;
        }
    };

    let today = if let Some(t) = today_arg {
        match SimpleDate::from_iso(&t) {
            Some(d) => d,
            None => {
                eprintln!("error: --today needs YYYY-MM-DD");
                return 2;
            }
        }
    } else {
        SimpleDate::today_local_or_utc()
    };

    let root = Path::new(&repo);
    let entries_dir = root.join("entries");
    let archive_dir = root.join("archive");
    if !entries_dir.is_dir() {
        eprintln!("error: entries directory not found: {}", entries_dir.display());
        return 2;
    }

    let mut changed: Vec<String> = Vec::new();
    let mut archived: Vec<String> = Vec::new();
    let mut distill: Vec<String> = Vec::new();
    let mut kept = 0usize;
    let mut archived_ids: HashSet<String> = HashSet::new();
    let mut io_failed = false;

    for path in sorted_md_files(&entries_dir) {
        let text = fs::read_to_string(&path).unwrap_or_default();
        let (mut fm, body) = parse_entry(&text);
        let fname = path.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
        let stem = path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();

        if fm_is_true(&fm, "locked") {
            kept += 1;
            continue;
        }
        let etype = fm_get_str(&fm, "type").to_string();
        let status_s = fm_get_str(&fm, "status");
        let status = if status_s.is_empty() { "active" } else { status_s };
        let mut updated = SimpleDate::from_iso(fm_get_str(&fm, "updated"));
        let salience = match fm.get("salience") {
            None => 1i64,
            Some(v) => match v.to_string_lossy().parse::<i64>() {
                Ok(n) => n,
                Err(_) => {
                    updated = None;
                    1
                }
            },
        };
        let updated = match updated {
            Some(u) => u,
            None => {
                println!("skip (bad frontmatter): {}", fname);
                continue;
            }
        };

        let decayed_str = fm_get_str(&fm, "decayed");
        let decayed_dt = if decayed_str.is_empty() { None } else { SimpleDate::from_iso(decayed_str) };
        let decay_base = match decayed_dt {
            Some(d) if d > updated => d,
            _ => updated,
        };
        let age = today.diff_days(updated).max(0);
        let decay_age = today.diff_days(decay_base).max(0);

        let mut mv = false;
        let mut new_salience = salience;
        let mut new_decayed: Option<String> = None;

        let ttl_expired = match fm.get("ttl_days") {
            Some(v) => {
                let s = v.to_string_lossy();
                if !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()) {
                    let tv = s.parse::<i64>().unwrap_or(0);
                    tv > 0 && age > tv
                } else {
                    false
                }
            }
            None => false,
        };

        if ttl_expired {
            mv = true;
        } else if etype == "intention" && (status == "done" || status == "dropped") {
            mv = true;
        } else if etype == "episode" {
            let steps = decay_age / 30;
            if steps > 0 {
                new_salience = salience - steps;
                new_decayed = Some(decay_base.add_days(steps * 30).to_iso());
                if new_salience <= 0 {
                    distill.push(fname.clone());
                    let overflow_days = decay_age - salience * 30;
                    if defer_distill_days > 0 && overflow_days < defer_distill_days {
                        new_salience = salience;
                        new_decayed = None;
                    } else {
                        mv = true;
                    }
                }
            }
        } else if etype == "fact" {
            let steps = decay_age / 90;
            if steps > 0 {
                new_salience = (salience - steps).max(1);
                if new_salience != salience {
                    new_decayed = Some(decay_base.add_days(steps * 90).to_iso());
                }
            }
        }

        let depth_s = fm_get_str(&fm, "depth");
        let depth = if depth_s.is_empty() { "surface" } else { depth_s }.to_string();
        let mut new_depth = depth.clone();
        if !mv && (etype == "fact" || etype == "episode") && depth == "surface" && age >= 30 {
            new_depth = "settled".to_string();
        }

        if mv {
            let mut moved_ok = true;
            if !dry_run {
                if let Err(e) = fs::create_dir_all(&archive_dir) {
                    eprintln!("error: cannot create archive dir {}: {}", archive_dir.display(), e);
                    moved_ok = false;
                    io_failed = true;
                } else {
                    let dest = unique_archive_dest(&archive_dir, &fname, today);
                    if let Err(e) = fs::rename(&path, &dest) {
                        eprintln!("error: cannot archive {} -> {}: {}", path.display(), dest.display(), e);
                        moved_ok = false;
                        io_failed = true;
                    }
                }
            }
            if moved_ok {
                archived.push(fname.clone());
                let id_s = fm_get_str(&fm, "id");
                archived_ids.insert(if id_s.is_empty() { stem } else { id_s.to_string() });
            }
        } else if new_salience != salience || new_depth != depth {
            let mut notes = Vec::new();
            if new_salience != salience {
                notes.push(format!("salience {} -> {}", salience, new_salience));
            }
            if new_depth != depth {
                notes.push(format!("depth {} -> {}", depth, new_depth));
            }
            let mut wrote_ok = true;
            if !dry_run {
                fm.insert("salience".to_string(), FmValue::Str(new_salience.to_string()));
                if new_depth != depth {
                    fm.insert("depth".to_string(), FmValue::Str(new_depth));
                }
                if let Some(nd) = new_decayed {
                    fm.insert("decayed".to_string(), FmValue::Str(nd));
                }
                if let Err(e) = fs::write(&path, dump_entry(&fm, &body)) {
                    eprintln!("error: cannot update {}: {}", path.display(), e);
                    wrote_ok = false;
                    io_failed = true;
                }
            }
            if wrote_ok {
                changed.push(format!("{}: {}", fname, notes.join(", ")));
            }
        } else {
            kept += 1;
        }
    }

    let pruned = prune_related(&entries_dir, &archived_ids, dry_run);

    for line in &changed {
        println!("decay: {}", line);
    }
    for name in &distill {
        println!("distill-candidate: {}", name);
    }
    for name in &archived {
        println!("archive: {}", name);
    }
    for name in &pruned {
        println!("prune-related: {}", name);
    }
    println!(
        "changed={} archived={} kept={}{}",
        changed.len(),
        archived.len(),
        kept,
        if dry_run { " (dry-run)" } else { "" }
    );
    if io_failed { 1 } else { 0 }
}
