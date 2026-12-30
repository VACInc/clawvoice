#[tokio::main(worker_threads = 4)]
async fn main() -> anyhow::Result<()> {
    tars_realtime_shim::server::serve().await
}
