use spacetimedb::{ReducerContext, Table, Timestamp};

/// Desired control state. Controllers write an absolute update target.
#[spacetimedb::table(accessor = trainer_config, public)]
pub struct TrainerConfig {
    #[primary_key]
    pub id: u8,
    pub target_updates: u64,
}

/// Applied training settings, reported by the trainer when they change.
#[spacetimedb::table(accessor = trainer_state, public)]
pub struct TrainerState {
    #[primary_key]
    pub id: u8,
    pub target_updates: u64,
    pub lr: f64,
    pub gamma: f64,
    pub batch_size: u64,
    pub temporal_size: u64,
    pub optimizer: String,
    pub update_chunk: u64,
    pub replay_capacity: u64,
}

/// Latest observed counters and loss. Replaceable telemetry, not configuration.
#[spacetimedb::table(accessor = trainer_telemetry, public)]
pub struct TrainerTelemetry {
    #[primary_key]
    pub id: u8,
    pub submitted_updates: u64,
    pub completed_updates: u64,
    pub replay_size: u64,
    pub loss: Option<f64>,
    /// Trainer-local monotonic elapsed time (not database arrival time).
    pub trainer_elapsed_micros: u64,
    pub reported_at: Timestamp,
}

#[spacetimedb::reducer(init)]
pub fn init(ctx: &ReducerContext) {
    ctx.db.trainer_config().insert(TrainerConfig { id: 0, target_updates: 0 });
}

#[spacetimedb::reducer]
pub fn set_target(ctx: &ReducerContext, target_updates: u64) {
    ctx.db.trainer_config().id().update(TrainerConfig { id: 0, target_updates });
}

#[spacetimedb::reducer]
pub fn report_state(
    ctx: &ReducerContext,
    target_updates: u64,
    lr: f64,
    // TODO: gamma should probably use a different representation with more precision near 1 and no valid representation outside 0..=1
    gamma: f64,
    batch_size: u64,
    temporal_size: u64,
    optimizer: String,
    update_chunk: u64,
    replay_capacity: u64,
) -> Result<(), String> {
    if !lr.is_finite() || lr <= 0.0 || !(0.0..=1.0).contains(&gamma)
        || batch_size == 0 || temporal_size == 0 || update_chunk == 0
        || replay_capacity < 2 || !matches!(optimizer.as_str(), "adam" | "sgd")
    {
        return Err("invalid trainer settings".into());
    }
    let row = TrainerState {
        id: 0, target_updates, lr, gamma, batch_size, temporal_size,
        optimizer, update_chunk, replay_capacity,
    };
    let table = ctx.db.trainer_state();
    if table.id().find(0).is_some() {
        table.id().update(row);
    } else {
        table.insert(row);
    }
    Ok(())
}

#[spacetimedb::reducer]
pub fn report_telemetry(
    ctx: &ReducerContext,
    submitted_updates: u64,
    completed_updates: u64,
    replay_size: u64,
    loss: Option<f64>,
    trainer_elapsed_micros: u64,
) -> Result<(), String> {
    if completed_updates > submitted_updates {
        return Err("completed updates cannot exceed submitted updates".into());
    }
    let row = TrainerTelemetry {
        id: 0, submitted_updates, completed_updates, replay_size, loss,
        trainer_elapsed_micros, reported_at: ctx.timestamp,
    };
    let table = ctx.db.trainer_telemetry();
    if table.id().find(0).is_some() {
        table.id().update(row);
    } else {
        table.insert(row);
    }
    Ok(())
}
