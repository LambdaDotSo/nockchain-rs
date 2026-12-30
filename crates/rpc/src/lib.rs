//! `nockr-rpc`: Lock-free MVCC Nockchain Public gRPC v2 + Private Miner gRPC v1
//! (`NockAppService`) + Enhanced Streaming & Mining v3 + HTTP/Prometheus.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]

#[allow(
    clippy::all,
    warnings,
    missing_docs,
    dead_code
)]
pub mod proto {
    pub mod nockchain {
        pub mod common {
            pub mod v1 {
                tonic::include_proto!("nockchain.common.v1");
            }
            pub mod v2 {
                tonic::include_proto!("nockchain.common.v2");
            }
        }
        pub mod private {
            pub mod v1 {
                tonic::include_proto!("nockchain.private.v1");
            }
        }
        pub mod public {
            pub mod v2 {
                tonic::include_proto!("nockchain.public.v2");
            }
        }
    }
    pub mod nockr {
        pub mod v3 {
            tonic::include_proto!("nockr.v3");
        }
    }
}

pub mod convert;
pub mod grpc;
pub mod http;
pub mod private_grpc;
pub mod server;

pub use grpc::RpcContext;
pub use private_grpc::{BlockBroadcastHook, MiningCoordinator, NockAppServiceImpl};
pub use server::{spawn_rpc_servers, RpcConfig, RpcServerHandle};
