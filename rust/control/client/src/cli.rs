use clap::Parser;
use std::{net::SocketAddr, num::NonZeroU64};

/// Start the database-controlled Zoorkhaneh trainer.
#[derive(Debug, Parser)]
#[command(after_help = "Engine arguments are forwarded to Python's Tyro parser. \
For engine help, use URI DATABASE UPDATE_CHUNK -- --help.")]
pub(crate) struct Args {
    /// SpaceTimeDB server URI.
    #[arg(long, default_value = "127.0.0.1:3000")]
    pub uri: String,
    /// SpaceTimeDB database name or identity.
    #[arg(long, env = "ZOORKHANEH_DATABASE", default_value = "zoorkhaneh")]
    pub database: String,
    /// TCP experience listener (set before engine arguments).
    #[arg(long, env = "ZOORKHANEH_EXPERIENCE_ADDR", default_value = "127.0.0.1:8081")]
    pub experience_addr: SocketAddr,
    /// HTTP policy listener (set before engine arguments).
    #[arg(long, env = "ZOORKHANEH_POLICY_ADDR", default_value = "127.0.0.1:8080")]
    pub policy_addr: SocketAddr,
    /// Maximum optimizer updates per scan.
    #[arg(long, default_value = "1")]
    pub update_chunk: NonZeroU64,
    /// Trainer configuration, passed verbatim to Tyro.
    #[arg(trailing_var_arg = true, allow_hyphen_values = true, num_args = 0..)]
    pub engine_args: Vec<String>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::{CommandFactory, error::ErrorKind};

    #[test]
    fn cli_definition_is_valid() {
        Args::command().debug_assert();
    }

    #[test]
    fn forwards_engine_arguments_unchanged() {
        let tail = ["--capacity", "65536", "--lr", "1e-4", "--gamma", "-0.5",
                    "initialization:create-actor", "--initialization.env", "CartPole-v1"];
        let args = Args::try_parse_from(
            ["zoorkhaneh-daemon", "http://localhost:3000", "db", "128"]
                .into_iter().chain(tail),
        ).unwrap();
        assert_eq!(args.uri, "http://localhost:3000");
        assert_eq!(args.database, "db");
        assert_eq!(args.update_chunk.get(), 128);
        assert_eq!(args.engine_args, tail.map(String::from).to_vec());
    }

    #[test]
    fn rejects_invalid_or_missing_daemon_arguments() {
        for chunk in ["0", "zoorkhaneh", "-1", "18446744073709551616"] {
            assert!(Args::try_parse_from(["daemon", "localhost", "db", chunk]).is_err());
        }
        assert_eq!(Args::try_parse_from(["daemon", "localhost", "db"])
            .unwrap_err().kind(), ErrorKind::MissingRequiredArgument);
        assert!(Args::try_parse_from(["daemon", "--control", "localhost", "db", "128"]).is_err());
    }

    #[test]
    fn listener_addresses_are_typed() {
        let args = Args::try_parse_from([
            "daemon", "--experience-addr", "127.0.0.1:0", "--policy-addr", "[::1]:8080",
            "localhost", "db", "128",
        ]).unwrap();
        assert_eq!(args.experience_addr.port(), 0);
        assert_eq!(args.policy_addr, "[::1]:8080".parse::<SocketAddr>().unwrap());
        assert!(Args::try_parse_from([
            "daemon", "--experience-addr", "invalid", "localhost", "db", "128",
        ]).is_err());
    }

    #[test]
    fn separate_daemon_and_engine_help() {
        assert_eq!(Args::try_parse_from(["daemon", "--help"]).unwrap_err().kind(),
                   ErrorKind::DisplayHelp);
        let args = Args::try_parse_from(["daemon", "localhost", "db", "128", "--", "--help"]).unwrap();
        assert_eq!(args.engine_args, vec![String::from("--help")]);
    }
}
