use spacetimedb::{ReducerContext, Table, Timestamp};

/// One trainer per database. Controllers write an absolute update target.
#[spacetimedb::table(accessor = trainer_config, public)]
pub struct TrainerConfig {
    #[primary_key]
    pub id: u8,
    pub target_updates: u64,
}

/// Last reported actual state, not a transaction log of optimizer steps.
#[spacetimedb::table(accessor = trainer_status, public)]
pub struct TrainerStatus {
    #[primary_key]
    pub id: u8,
    pub target_updates: u64,
    pub submitted_updates: u64,
    pub completed_updates: u64,
    pub replay_size: u64,
    pub loss: Option<f64>,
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
pub fn report_status(
    ctx: &ReducerContext,
    target_updates: u64,
    submitted_updates: u64,
    completed_updates: u64,
    replay_size: u64,
    loss: Option<f64>,
) -> Result<(), String> {
    if completed_updates > submitted_updates {
        return Err("completed updates cannot exceed submitted updates".into());
    }
    let row = TrainerStatus {
        id: 0,
        target_updates,
        submitted_updates,
        completed_updates,
        replay_size,
        loss,
        reported_at: ctx.timestamp,
    };
    let table = ctx.db.trainer_status();
    if table.id().find(0).is_some() {
        table.id().update(row);
    } else {
        table.insert(row);
    }
    Ok(())
}
