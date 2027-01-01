#![forbid(unsafe_code)]

mod math;
mod handle;
mod shapes;
mod broadphase;
mod narrowphase;
mod joints;
mod solver;
mod world;
mod bench_scenes;
mod update;

const VERSION: &str = "0.2.0";

fn print_help() {
    println!("Clack3D {} — Pure-Clack 3D Physics Engine", VERSION);
    println!("");
    println!("USAGE:");
    println!("  clack3d bench [--bench NAME|all] [--workers N] [--repeats N] [--profile]");
    println!("  clack3d verify");
    println!("  clack3d update [--check | --skip | --auto on|off|status]");
    println!("  clack3d --version | --help");
    println!("");
    println!("BENCHMARKS:");
    println!("  large_pyramid, many_pyramids, joint_grid, sleep, mesh_drop, buoyancy, convex_pile, all");
}

fn main() {
    let args = std::env::args();
    if args.len() > 1 {
        let cmd = args[1].as_str();
        if cmd == "--version" || cmd == "-V" || cmd == "version" {
            println!("clack3d {}", VERSION);
            return;
        }
        if cmd == "--help" || cmd == "-h" || cmd == "help" {
            print_help();
            return;
        }
        if cmd == "update" {
            let mut sub: Vec<String> = Vec::new();
            for i in 2..args.len() { sub.push(args[i].clone()); }
            let code = update::handle_update_args(&sub, VERSION);
            if code != 0 { std::process::exit(code); }
            return;
        }
        if cmd == "verify" {
            println!("Clack3D {} Physics Accuracy & Cross-Thread Determinism Check", VERSION);
            println!("----------------------------------------------------------------------------------");
            let ok = bench_scenes::run_physics_verify();
            if !ok { std::process::exit(1); }
            return;
        }
    }

    // Default / `bench` subcommand
    let mut bench_name = String::from("all");
    let mut workers: usize = 6;
    let mut repeats: usize = 2;
    let mut show_profile = false;

    let mut i: usize = if args.len() > 1 && args[1].as_str() == "bench" { 2 } else { 1 };
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--bench" || a == "-b" {
            if i + 1 < args.len() { bench_name = args[i + 1].clone(); i += 1; }
        } else if a == "--workers" || a == "-w" {
            if i + 1 < args.len() { workers = args[i + 1].parse::<usize>().unwrap_or(6); i += 1; }
        } else if a == "--repeats" || a == "-r" {
            if i + 1 < args.len() { repeats = args[i + 1].parse::<usize>().unwrap_or(2); i += 1; }
        } else if a == "--profile" || a == "-p" {
            show_profile = true;
        } else if a == "--version" || a == "-V" {
            println!("clack3d {}", VERSION);
            return;
        } else if a == "--help" || a == "-h" {
            print_help();
            return;
        }
        i += 1;
    }

    let list = if bench_name == "all" {
        vec!["large_pyramid", "many_pyramids", "joint_grid", "sleep", "mesh_drop", "buoyancy", "convex_pile"]
    } else {
        vec![bench_name.as_str()]
    };

    println!("Clack3D {} Benchmark (workers={}, repeats={})", VERSION, workers, repeats);
    println!("----------------------------------------------------------------------------------");
    for k in 0..list.len() {
        let r = bench_scenes::run_benchmark_opts(list[k], workers, repeats, show_profile);
        println!(
            "{:<15} steps={:<4} bodies={:<6} contacts={:<6} joints={:<6} min={:>8.2} ms ({:.3} ms/step) hash={:#018x}",
            r.name, r.steps, r.bodies, r.contacts, r.joints, r.min_ms, r.avg_step_ms, r.state_hash
        );
    }
    update::maybe_print_update_notice(VERSION);
}
