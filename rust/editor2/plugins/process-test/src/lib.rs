use std::{
    collections::{HashMap, HashSet},
    fs::File,
    io::Read,
    str::{from_utf8, FromStr},
};

use framework::{
    app,
    serde_json::{self, json},
    App, Canvas, Size, Ui, WidgetData,
};
use lsp_types::{
    notification::{
        DidChangeTextDocument, DidOpenTextDocument, DidSaveTextDocument, Initialized, Notification,
    },
    request::{
        DocumentSymbolRequest, Initialize, Request, SemanticTokensFullRequest,
        WorkspaceSymbolRequest,
    },
    ClientCapabilities, DidChangeTextDocumentParams, DidOpenTextDocumentParams,
    DocumentSymbol, DocumentSymbolClientCapabilities, DocumentSymbolParams,
    DocumentSymbolResponse, OneOf, WorkspaceSymbol,
    DidSaveTextDocumentParams, InitializeParams, InitializeResult, InitializedParams,
    MessageActionItemCapabilities, PartialResultParams, Position,
    PublishDiagnosticsClientCapabilities, Range, SemanticTokensParams,
    ShowDocumentClientCapabilities, ShowMessageRequestClientCapabilities, SymbolKind,
    SymbolKindCapability, SymbolTag, TagSupport, TextDocumentClientCapabilities,
    TextDocumentContentChangeEvent, TextDocumentIdentifier, TextDocumentItem, Url,
    VersionedTextDocumentIdentifier, WindowClientCapabilities, WorkDoneProgressParams,
    WorkspaceClientCapabilities, WorkspaceFolder, WorkspaceSymbolClientCapabilities,
    WorkspaceSymbolParams, WorkspaceSymbolResolveSupportCapability,
};
use serde::{Deserialize, Serialize};

#[derive(Clone, Deserialize, Serialize, Debug)]
struct TokenRequestMeta {
    path: String,
    document_version: usize,
    // Which quiescent period the request was sent in (see ServerStatus::quiescent_generation).
    #[serde(default)]
    quiescent_generation: usize,
}

#[derive(Clone, Deserialize, Serialize, Debug)]
struct Tokens {
    path: String,
    document_version: usize,
    tokens: Vec<u64>,
}

#[derive(Clone, Deserialize, Serialize, Debug)]
struct Data {
    message_type: HashMap<String, String>,
    last_request_id: usize,
    messages_by_type: HashMap<String, Vec<String>>,
    token_request_metadata: HashMap<String, TokenRequestMeta>,
    open_files: HashSet<String>,
    files_to_open: HashSet<OpenFileInfo>,
    widget_data: WidgetData,
    y_scroll_offset: f32,
    token_cache: HashMap<String, Tokens>,
}

// Live state of one rust-analyzer process. Not persisted, like `processes`:
// the servers are started fresh each run.
#[derive(Default)]
struct ServerStatus {
    // Has been quiescent (done loading) at least once, so files are opened
    // and requests get real answers.
    initialized: bool,
    quiescent: bool,
    // Bumped every time the server becomes quiescent.
    quiescent_generation: usize,
    // Token requests to (re)send once the server is quiescent, keyed by path
    // -> document version. rust-analyzer answers null while still loading.
    tokens_to_retry: HashMap<String, usize>,
    // A workspace/symbol result waiting on textDocument/documentSymbol for
    // the full range of each symbol.
    pending_symbols: Option<PendingSymbols>,
}

// rust-analyzer's workspace/symbol locations only cover a symbol's name. The
// full extent (e.g. a whole function) comes from textDocument/documentSymbol,
// where it is `range` and the name is `selectionRange`.
struct PendingSymbols {
    symbols: Vec<WorkspaceSymbol>,
    // documentSymbol request id -> file it was for
    outstanding: HashMap<String, Url>,
    // (uri, name range) -> full range
    full_ranges: HashMap<RangeKey, Range>,
}

type RangeKey = (String, u32, u32, u32, u32);

fn range_key(uri: &Url, range: &Range) -> RangeKey {
    (
        uri.to_string(),
        range.start.line,
        range.start.character,
        range.end.line,
        range.end.character,
    )
}

fn collect_full_ranges(uri: &Url, symbols: &[DocumentSymbol], out: &mut HashMap<RangeKey, Range>) {
    for symbol in symbols {
        out.insert(range_key(uri, &symbol.selection_range), symbol.range);
        if let Some(children) = &symbol.children {
            collect_full_ranges(uri, children, out);
        }
    }
}

struct ProcessSpawner {
    state: Data,
    processes: HashMap<String, u32>,
    servers: HashMap<u32, ServerStatus>,
    remaining_message: String,
}

#[derive(Clone, Deserialize, Serialize)]
pub enum Edit {
    Insert(usize, usize, Vec<u8>),
    Delete(usize, usize),
}

#[derive(Serialize, Deserialize, Clone)]
struct EditWithPath {
    edit: Edit,
    path: String,
}

#[derive(Serialize, Deserialize, Clone)]
struct MultiEditWithPath {
    version: usize,
    edits: Vec<Edit>,
    path: String,
}

#[derive(Clone, Deserialize, Serialize)]
struct TokensWithVersion {
    tokens: Vec<u64>,
    version: usize,
    path: String,
}

#[derive(Debug)]
enum ParseError {
    // The header has no usable Content-Length. `consumed` skips past it.
    InvalidHeader { header: String, consumed: usize },
    // The body wasn't JSON. `consumed` skips past it.
    InvalidJson { error: String, consumed: usize },
}

// TODO:
// I need to properly handle versions of tokens and make sure I always use the latest.
// I need to actually update my tokens myself and then get the refresh.

impl ProcessSpawner {
    fn next_request_id(&mut self) -> String {
        self.state.last_request_id += 1;
        format!("client/{}", self.state.last_request_id)
    }

    fn request(&mut self, id: String, method: &str, params: &str) -> String {
        // construct the request and add the headers including content-length
        let body = format!(
            "{{\"jsonrpc\":\"{}\",\"id\":\"{}\",\"method\":\"{}\",\"params\":{}}}",
            "2.0", id, method, params
        );
        let content_length = body.len();
        let headers = format!("Content-Length: {}\r\n\r\n", content_length);
        format!("{}{}", headers, body)
    }

    fn send_request(&mut self, process_id: u32, method: &str, params: &str) -> String {
        let id = self.next_request_id();
        let request = self.request(id.clone(), method, params);
        self.state
            .message_type
            .insert(id.clone(), method.to_string());
        self.send_message(process_id, request);
        id
    }

    fn notification(&self, method: &str, params: &str) -> String {
        let body = format!(
            "{{\"jsonrpc\":\"{}\",\"method\":\"{}\",\"params\":{}}}",
            "2.0", method, params
        );
        let content_length = body.len();
        let headers = format!("Content-Length: {}\r\n\r\n", content_length);
        format!("{}{}", headers, body)
    }

    fn initialize_rust_analyzer(&mut self, root_path: String) {
        // println!("Initializing rust analyzer");
        let process_id = self.start_process(find_rust_analyzer());
        self.processes.insert(root_path.clone(), process_id);
        self.servers.insert(process_id, ServerStatus::default());

        #[allow(deprecated)]
        // Root path is deprecated, but I also need to specify it
        // TODO: set initialization options like rust-analyzer.semanticHighlighting.punctuation.enable
        let mut initialize_params = InitializeParams {
            process_id: Some(process_id),
            root_path: Some(root_path.clone()),
            root_uri: Some(Url::from_str(&format!("file://{}", root_path)).unwrap()),
            initialization_options: Some(json!({
                "workspace":{
                    "symbol": {
                        "search": {
                            "limit": 10000,
                        }
                    }
                }
            })),
            capabilities: ClientCapabilities::default(),
            trace: None,
            workspace_folders: Some(vec![WorkspaceFolder {
                uri: Url::from_str(&format!("file://{}", root_path.clone())).unwrap(),
                name: "editor2".to_string(),
            }]),
            client_info: None,
            locale: None,
        };
        initialize_params.capabilities.window = Some(WindowClientCapabilities {
            work_done_progress: Some(true),
            show_message: Some(ShowMessageRequestClientCapabilities {
                message_action_item: Some(MessageActionItemCapabilities {
                    additional_properties_support: Some(true),
                }),
            }),
            show_document: Some(ShowDocumentClientCapabilities { support: true }),
        });

        // TODO: Workspace symbols don't give me enough hierarchy
        // I need to get the hierarchy from textDocument.documentSymbol.
        // Hopefully that will give me enough information to show the kinds
        // of things I'm looking for.
        let mut workspace_capabilities = WorkspaceClientCapabilities::default();
        workspace_capabilities.symbol = Some(WorkspaceSymbolClientCapabilities {
            dynamic_registration: None,
            symbol_kind: Some(SymbolKindCapability {
                value_set: Some(vec![
                    SymbolKind::FILE,
                    SymbolKind::MODULE,
                    SymbolKind::NAMESPACE,
                    SymbolKind::PACKAGE,
                    SymbolKind::CLASS,
                    SymbolKind::METHOD,
                    SymbolKind::PROPERTY,
                    SymbolKind::FIELD,
                    SymbolKind::CONSTRUCTOR,
                    SymbolKind::ENUM,
                    SymbolKind::INTERFACE,
                    SymbolKind::FUNCTION,
                    SymbolKind::VARIABLE,
                    SymbolKind::CONSTANT,
                    SymbolKind::STRING,
                    SymbolKind::NUMBER,
                    SymbolKind::BOOLEAN,
                    SymbolKind::ARRAY,
                    SymbolKind::OBJECT,
                    SymbolKind::KEY,
                    SymbolKind::NULL,
                    SymbolKind::ENUM_MEMBER,
                    SymbolKind::STRUCT,
                    SymbolKind::EVENT,
                    SymbolKind::OPERATOR,
                    SymbolKind::TYPE_PARAMETER,
                ]),
            }),
            tag_support: Some(TagSupport {
                value_set: vec![SymbolTag::DEPRECATED],
            }),
            resolve_support: Some(WorkspaceSymbolResolveSupportCapability {
                properties: vec!["location.range".to_string()],
            }),
        });

        initialize_params.capabilities.workspace = Some(workspace_capabilities);

        let text_document = TextDocumentClientCapabilities {
            publish_diagnostics: Some(PublishDiagnosticsClientCapabilities {
                version_support: Some(true),
                ..PublishDiagnosticsClientCapabilities::default()
            }),
            // Nested DocumentSymbols carry both the full range and the name range.
            document_symbol: Some(DocumentSymbolClientCapabilities {
                hierarchical_document_symbol_support: Some(true),
                ..DocumentSymbolClientCapabilities::default()
            }),
            ..TextDocumentClientCapabilities::default()
        };

        initialize_params.capabilities.text_document = Some(text_document);

        // Ask rust-analyzer to tell us when it is actually ready (quiescent),
        // rather than guessing from $/progress percentages.
        initialize_params.capabilities.experimental = Some(json!({
            "serverStatusNotification": true,
        }));

        self.send_request(
            process_id,
            Initialize::METHOD,
            &serde_json::to_string(&initialize_params).unwrap(),
        );

        let params: <Initialized as Notification>::Params = InitializedParams {};
        let request = self.notification(
            Initialized::METHOD,
            &serde_json::to_string(&params).unwrap(),
        );
        self.send_message(process_id, request);
    }

    fn resolve_workspace_symbols(&mut self, process_id: u32) {
        let params: <WorkspaceSymbolRequest as Request>::Params = WorkspaceSymbolParams {
            partial_result_params: PartialResultParams {
                partial_result_token: None,
            },
            work_done_progress_params: WorkDoneProgressParams {
                work_done_token: None,
            },
            query: "#".to_string(),
        };
        self.send_request(
            process_id,
            WorkspaceSymbolRequest::METHOD,
            &serde_json::to_string(&params).unwrap(),
        );
    }

    // TODO: I should probably ask the editor what files are open

    fn open_file(&mut self, file_info: &OpenFileInfo) {
        if !file_info.path.ends_with(".rs") {
            return;
        }

        let mut file = File::open(file_info.path.clone()).unwrap();
        let mut contents = String::new();
        let file_results = file.read_to_string(&mut contents);
        if let Err(err) = file_results {
            println!("Error reading file!: {} {}", file_info.path, err);
            return;
        }

        let params: <DidOpenTextDocument as Notification>::Params = DidOpenTextDocumentParams {
            text_document: TextDocumentItem {
                uri: Url::from_str(&format!("file://{}", &file_info.path)).unwrap(),
                language_id: "rust".to_string(),
                version: 0,
                text: contents,
            },
        };

        let notify = self.notification(
            DidOpenTextDocument::METHOD,
            &serde_json::to_string(&params).unwrap(),
        );
        if let Some(process_id) = self.find_process_id(&file_info.path) {
            self.send_message(process_id, notify);
        }

        self.state.open_files.insert(file_info.path.clone());
        self.state.files_to_open.remove(file_info);
    }

    fn request_tokens(&mut self, path: &str, document_version: usize) {
        let Some(process_id) = self.find_process_id(path) else {
            return;
        };
        let status = self.servers.get_mut(&process_id).unwrap();
        if !status.initialized {
            let version = status
                .tokens_to_retry
                .entry(path.to_string())
                .or_insert(document_version);
            *version = (*version).max(document_version);
            return;
        }
        let quiescent_generation = status.quiescent_generation;
        let params: <SemanticTokensFullRequest as Request>::Params = SemanticTokensParams {
            text_document: TextDocumentIdentifier {
                uri: Url::from_str(&format!("file://{}", path)).unwrap(),
            },
            partial_result_params: PartialResultParams::default(),
            work_done_progress_params: WorkDoneProgressParams::default(),
        };

        let token_request = self.send_request(
            process_id,
            SemanticTokensFullRequest::METHOD,
            &serde_json::to_string(&params).unwrap(),
        );

        self.state.token_request_metadata.insert(
            token_request,
            TokenRequestMeta {
                path: path.to_string(),
                document_version,
                quiescent_generation,
            },
        );
    }

    fn update_document(&mut self, edits: &MultiEditWithPath) {
        let path = edits.path.clone();
        let version = edits.version;
        let mut content_changes = vec![];
        for edit in edits.edits.iter() {
            match edit {
                Edit::Insert(line, column, bytes) => {
                    // NOTE: for inserts we just always do the starting position
                    // I think we'd have do something else for replacements.
                    content_changes.push(TextDocumentContentChangeEvent {
                        range: Some(Range {
                            start: Position {
                                line: *line as u32,
                                character: *column as u32,
                            },
                            end: Position {
                                line: *line as u32,
                                character: *column as u32,
                            },
                        }),
                        range_length: None,
                        text: from_utf8(bytes).unwrap().to_string(),
                    })
                }
                Edit::Delete(line, column) => {
                    // TODO: Should we do a +1 here?
                    content_changes.push(TextDocumentContentChangeEvent {
                        range: Some(Range {
                            start: Position {
                                line: *line as u32,
                                character: *column as u32,
                            },
                            end: Position {
                                line: *line as u32,
                                character: *column as u32 + 1,
                            },
                        }),
                        range_length: None,
                        text: "".to_string(),
                    })
                }
            }
        }

        let params: <DidChangeTextDocument as Notification>::Params = DidChangeTextDocumentParams {
            text_document: VersionedTextDocumentIdentifier {
                uri: Url::from_str(&format!("file://{}", path)).unwrap(),
                version: version as i32,
            },
            content_changes,
        };
        let request = self.notification(
            DidChangeTextDocument::METHOD,
            &serde_json::to_string(&params).unwrap(),
        );
        if let Some(process_id) = self.find_process_id(&path) {
            self.send_message(process_id, request);
        }
    }

    fn initialized(&mut self, process_id: u32) {
        // TODO: Get list of initial open files
        self.servers.get_mut(&process_id).unwrap().initialized = true;
        self.resolve_workspace_symbols(process_id);
        // Token requests for these were queued in tokens_to_retry, which the
        // caller sends after this so each didOpen goes out first.
        for info in self.state.files_to_open.clone().iter() {
            if self.find_process_id(&info.path) == Some(process_id) {
                self.open_file(info);
            }
        }
    }

    fn resolve_symbol_ranges(&mut self, process_id: u32, symbols: Vec<WorkspaceSymbol>) {
        let uris: HashSet<Url> = symbols
            .iter()
            .filter_map(|symbol| match &symbol.location {
                OneOf::Left(location) => Some(location.uri.clone()),
                OneOf::Right(_) => None,
            })
            .collect();
        let mut outstanding = HashMap::new();
        for uri in uris {
            let params: <DocumentSymbolRequest as Request>::Params = DocumentSymbolParams {
                text_document: TextDocumentIdentifier { uri: uri.clone() },
                work_done_progress_params: WorkDoneProgressParams::default(),
                partial_result_params: PartialResultParams::default(),
            };
            let id = self.send_request(
                process_id,
                DocumentSymbolRequest::METHOD,
                &serde_json::to_string(&params).unwrap(),
            );
            outstanding.insert(id, uri);
        }
        // A newer workspace/symbol result replaces any still being resolved.
        self.servers.get_mut(&process_id).unwrap().pending_symbols = Some(PendingSymbols {
            symbols,
            outstanding,
            full_ranges: HashMap::new(),
        });
        self.publish_symbols_if_resolved(process_id);
    }

    fn on_document_symbols(&mut self, process_id: u32, id: &str, message: &serde_json::Value) {
        let status = self.servers.get_mut(&process_id).unwrap();
        let Some(pending) = status.pending_symbols.as_mut() else {
            return;
        };
        // Stale: belongs to a workspace/symbol result that was replaced.
        let Some(uri) = pending.outstanding.remove(id) else {
            return;
        };
        if let Some(error) = message.get("error") {
            println!("documentSymbol failed for {}: {}", uri, error);
        } else {
            match serde_json::from_value::<Option<DocumentSymbolResponse>>(message["result"].clone()) {
                Ok(Some(DocumentSymbolResponse::Nested(symbols))) => {
                    collect_full_ranges(&uri, &symbols, &mut pending.full_ranges);
                }
                // `[]` deserializes as Flat since the enum is untagged: the file has no symbols.
                Ok(Some(DocumentSymbolResponse::Flat(symbols))) if symbols.is_empty() => {}
                Ok(Some(DocumentSymbolResponse::Flat(_))) => panic!(
                    "documentSymbol for {} returned flat symbols; we advertise hierarchicalDocumentSymbolSupport",
                    uri
                ),
                Ok(None) => println!("documentSymbol returned null for {}", uri),
                Err(err) => panic!("Malformed documentSymbol response for {} ({}): {}", uri, err, message),
            }
        }
        self.publish_symbols_if_resolved(process_id);
    }

    fn publish_symbols_if_resolved(&mut self, process_id: u32) {
        let status = self.servers.get_mut(&process_id).unwrap();
        if !status.pending_symbols.as_ref().is_some_and(|p| p.outstanding.is_empty()) {
            return;
        }
        let PendingSymbols { mut symbols, full_ranges, .. } = status.pending_symbols.take().unwrap();
        let mut unresolved = 0;
        for symbol in symbols.iter_mut() {
            if let OneOf::Left(location) = &mut symbol.location {
                match full_ranges.get(&range_key(&location.uri, &location.range)) {
                    Some(full) => location.range = *full,
                    None => unresolved += 1,
                }
            }
        }
        if unresolved > 0 {
            // Macro-generated items (derives, thread_local!, app!) and crate roots have
            // no documentSymbol entry; their workspace/symbol range is all there is.
            println!("{} workspace symbols have no documentSymbol entry; keeping their original range", unresolved);
        }
        self.send_event("workspace/symbols", serde_json::to_string(&symbols).unwrap());
    }
}

#[derive(Clone, Deserialize, Serialize, Debug, PartialEq, Eq, Hash)]
struct OpenFileInfo {
    path: String,
    version: usize,
}

impl App for ProcessSpawner {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn start(&mut self) {
        self.subscribe("text_change_multi");
        self.subscribe("lith/open-file");
        self.subscribe("lith/save_file");
        self.subscribe("lith/token_request");
    }

    fn draw(&mut self) {
        let mut canvas = Canvas::new();

        let ui = Ui::new();
        let ui = ui.pane(
            self.state.widget_data.size,
            (0.0, self.state.y_scroll_offset),
            ui.list(
                (0.0, self.state.y_scroll_offset),
                self.state.messages_by_type.iter(),
                |ui, item| ui.container(ui.text(&format!("{}: {}", item.0, item.1.len()))),
            ),
        );
        ui.draw(&mut canvas);

        canvas.translate(0.0, 100.0);
        let ui = Ui::new();
        let ui = ui.text(&format!("{:#?}", self.state.open_files));
        ui.draw(&mut canvas);
    }

    fn on_click(&mut self, _x: f32, _y: f32) {
        let process_ids = self.processes.values().copied().collect::<Vec<_>>();
        for process_id in process_ids {
            self.resolve_workspace_symbols(process_id);
        }
    }

    fn on_key(&mut self, _input: framework::KeyboardInput) {}

    fn on_scroll(&mut self, _x: f64, _y: f64) {
        self.state.y_scroll_offset += _y as f32;
        if self.state.y_scroll_offset > 0.0 {
            self.state.y_scroll_offset = 0.0;
        }
    }

    fn on_event(&mut self, kind: String, event: String) {
        match kind.as_str() {
            "text_change_multi" => {
                let edits: MultiEditWithPath = serde_json::from_str(&event).unwrap();

                // TODO: I need a list of file types for which
                // I have an lsp
                if !edits.path.ends_with(".rs") {
                    return;
                }
                if !self.state.open_files.contains(&edits.path) {
                    self.open_file(&OpenFileInfo {
                        path: edits.path.clone(),
                        version: 0,
                    });
                }
                self.update_document(&edits);
                self.request_tokens(&edits.path, edits.version);
            }
            "lith/open-file" => {
                let info: OpenFileInfo = serde_json::from_str(&event).unwrap();
                if self.state.open_files.contains(&info.path) {
                    return;
                }
                if !info.path.ends_with(".rs") {
                    return;
                }

                if self.find_process_id(&info.path).is_none() {
                    if let Some(root_path) = Self::find_dir_with_cargo_toml(&info.path) {
                        self.initialize_rust_analyzer(root_path);
                    } else {
                        println!("Couldn't find root path for {}", info.path);
                        return;
                    }
                }

                self.state.files_to_open.insert(info.clone());
                let server_ready = self
                    .find_process_id(&info.path)
                    .is_some_and(|process_id| self.servers[&process_id].initialized);
                if server_ready {
                    self.open_file(&info);
                }
                self.request_tokens(&info.path, info.version);
            }
            "lith/save_file" => {
                let path = event;
                let params: <DidSaveTextDocument as Notification>::Params =
                    DidSaveTextDocumentParams {
                        text_document: TextDocumentIdentifier {
                            uri: Url::from_str(&format!("file://{}", path)).unwrap(),
                        },
                        // TODO: Send the text to be safe
                        text: None,
                    };

                let notify = self.notification(
                    DidSaveTextDocument::METHOD,
                    &serde_json::to_string(&params).unwrap(),
                );
                if let Some(process_id) = self.find_process_id(&path) {
                    self.send_message(process_id, notify);
                }
            }
            "lith/token_request" => {
                let meta: TokenRequestMeta = serde_json::from_str(&event).unwrap();
                // TODO: Check version?
                if let Some(tokens) = self.state.token_cache.get(&meta.path) {
                    self.send_event(
                        "tokens_with_version",
                        serde_json::to_string(&TokensWithVersion {
                            tokens: tokens.tokens.clone(),
                            version: meta.document_version,
                            path: meta.path.clone(),
                        })
                        .unwrap(),
                    );
                }
            }
            _ => {
                println!("Unknown event: {}", kind);
            }
        }
    }

    fn get_state(&self) -> String {
        serde_json::to_string(&self.state).unwrap()
    }

    fn on_process_message(&mut self, process_id: u32, message: String) {
        // Output arrives in arbitrary chunks, so a message can span calls.
        self.remaining_message.push_str(&message);
        let mut offset = 0;
        loop {
            match parse_json_rpc_message(&self.remaining_message[offset..]) {
                Ok(Some((value, consumed))) => {
                    offset += consumed;
                    self.process_message(process_id, &value);
                }
                Ok(None) => break,
                Err(err) => {
                    println!("Dropping malformed message from process {}: {:?}", process_id, err);
                    offset += match err {
                        ParseError::InvalidHeader { consumed, .. } => consumed,
                        ParseError::InvalidJson { consumed, .. } => consumed,
                    };
                }
            }
        }
        self.remaining_message.drain(..offset);
    }

    fn set_state(&mut self, state: String) {
        let value: Data = serde_json::from_str(&state).unwrap();
        self.state.widget_data = value.widget_data;
    }

    fn on_size_change(&mut self, width: f32, height: f32) {
        self.state.widget_data.size.width = width;
        self.state.widget_data.size.height = height;
    }

    fn on_move(&mut self, x: f32, y: f32) {
        self.state.widget_data.position = framework::Position { x, y };
    }

    fn get_position(&self) -> framework::Position {
        self.state.widget_data.position
    }

    fn get_size(&self) -> Size {
        self.state.widget_data.size
    }

    fn get_initial_state(&self) -> String {
        let init = Self::init();
        serde_json::to_string(&init.state).unwrap()
    }
}

impl ProcessSpawner {
    fn init() -> Self {
        ProcessSpawner {
            state: Data {
                message_type: HashMap::new(),
                token_request_metadata: HashMap::new(),
                open_files: HashSet::new(),
                files_to_open: HashSet::new(),
                last_request_id: 0,
                messages_by_type: HashMap::new(),
                widget_data: WidgetData::default(),
                y_scroll_offset: 0.0,
                token_cache: HashMap::new(),
            },
            processes: HashMap::new(),
            servers: HashMap::new(),
            remaining_message: String::new(),
        }
    }

    fn process_message(&mut self, process_id: u32, message: &serde_json::Value) {
        if let Some(id) = message["id"].as_str() {
            // Each request gets exactly one response, so the entry can go.
            if let Some(method) = self.state.message_type.remove(id) {
                self.state
                    .messages_by_type
                    .entry(method.to_string())
                    .or_default()
                    .push(message.to_string());

                if method == "textDocument/semanticTokens/full" {
                    let meta = self.state.token_request_metadata.remove(id).unwrap();
                    let Some(tokens) = get_token_data(message) else {
                        // Not ready yet (null) or rejected (e.g. content modified).
                        // Retry for the newest version once the server is quiescent.
                        let status = self.servers.get_mut(&process_id).unwrap();
                        let version = status
                            .tokens_to_retry
                            .entry(meta.path.clone())
                            .or_insert(meta.document_version);
                        *version = (*version).max(meta.document_version);
                        // If the server became ready after we sent this, it is worth asking
                        // right away. Otherwise wait for the next quiescent transition so a
                        // file the server won't handle can't cause a request loop.
                        if status.quiescent
                            && meta.quiescent_generation < status.quiescent_generation
                        {
                            self.retry_tokens(process_id);
                        }
                        return;
                    };
                    self.state.token_cache.insert(
                        meta.path.clone(),
                        Tokens {
                            path: meta.path.clone(),
                            document_version: meta.document_version,
                            tokens: tokens.clone(),
                        },
                    );
                    self.send_event(
                        "tokens_with_version",
                        serde_json::to_string(&TokensWithVersion {
                            tokens,
                            version: meta.document_version,
                            path: meta.path.clone(),
                        })
                        .unwrap(),
                    );
                }
                if method == "workspace/symbol" {
                    match serde_json::from_value::<Option<Vec<WorkspaceSymbol>>>(message["result"].clone()) {
                        Ok(Some(symbols)) => self.resolve_symbol_ranges(process_id, symbols),
                        Ok(None) => println!("workspace/symbol returned null: {}", message),
                        Err(err) => panic!("Malformed workspace/symbol response ({}): {}", err, message),
                    }
                }
                if method == "textDocument/documentSymbol" {
                    let id = id.to_string();
                    self.on_document_symbols(process_id, &id, message);
                }
                if method == "initialize" {
                    let result = message.get("result").unwrap();
                    let parsed_message =
                        serde_json::from_value::<InitializeResult>(result.clone()).unwrap();

                    if let Some(token_provider) =
                        parsed_message.capabilities.semantic_tokens_provider
                    {
                        match token_provider {
                            lsp_types::SemanticTokensServerCapabilities::SemanticTokensOptions(options) => {
                                self.send_event("token_options", serde_json::to_string(&options.legend).unwrap());
                            }
                            lsp_types::SemanticTokensServerCapabilities::SemanticTokensRegistrationOptions(options) => {
                                self.send_event("token_options", serde_json::to_string(&options.semantic_tokens_options.legend).unwrap());
                            },
                        }
                    }
                }
            }
        } else {
            // This isn't in response to a message we sent
            let method = message["method"].as_str();
            if let Some(method) = method {
                match method {
                    "experimental/serverStatus" => {
                        let params = &message["params"];
                        if params["health"].as_str() != Some("ok") {
                            println!("rust-analyzer status: {}", params);
                        }
                        let quiescent = params["quiescent"].as_bool().unwrap_or(false);
                        let status = self.servers.get_mut(&process_id).unwrap();
                        let became_quiescent = quiescent && !status.quiescent;
                        status.quiescent = quiescent;
                        if became_quiescent {
                            status.quiescent_generation += 1;
                            if !status.initialized {
                                self.initialized(process_id);
                            }
                            self.retry_tokens(process_id);
                        }
                    }
                    "textDocument/publishDiagnostics" => {
                        let diagnostic = serde_json::to_string(&message.get("params")).unwrap();
                        self.state
                            .messages_by_type
                            .entry("diagnostics".to_string())
                            .or_default()
                            .push(diagnostic.clone());
                        self.send_event("diagnostics", diagnostic);
                    }
                    _ => {}
                }
            }
        }
    }

    fn retry_tokens(&mut self, process_id: u32) {
        let status = self.servers.get_mut(&process_id).unwrap();
        for (path, version) in std::mem::take(&mut status.tokens_to_retry) {
            self.request_tokens(&path, version);
        }
    }

    fn find_dir_with_cargo_toml(path: &str) -> Option<String> {
        let mut path = path.to_string();
        loop {
            let mut cargo_toml = path.clone();
            cargo_toml.push_str("/Cargo.toml");
            if std::path::Path::new(&cargo_toml).exists() {
                return Some(path);
            }
            if let Some(index) = path.rfind('/') {
                path = path[0..index].to_string();
            } else {
                return None;
            }
        }
    }

    fn find_existing_root(&self, path: &str) -> Option<String> {
        for root in self.processes.keys() {
            if path.starts_with(root) {
                return Some(root.clone());
            }
        }
        None
    }

    fn find_process_id(&self, path: &str) -> Option<u32> {
        if let Some(root) = self.find_existing_root(path) {
            self.processes.get(&root).copied()
        } else {
            None
        }
    }
}

fn _extract_tokens(path: String, message: &serde_json::Value) -> Vec<u8> {
    let result = &message["result"];
    let data = &result["data"];
    serde_json::to_string(&json!({
        "path": path,
        "tokens": data,
    }))
    .unwrap()
    .into_bytes()
}

// None when the server had no tokens for us: a `null` result (rust-analyzer
// is still loading) or an error response (e.g. content modified).
fn get_token_data(message: &serde_json::Value) -> Option<Vec<u64>> {
    if let Some(error) = message.get("error") {
        println!("Semantic token request failed: {}", error);
        return None;
    }
    let result = &message["result"];
    if result.is_null() {
        return None;
    }
    match serde_json::from_value(result["data"].clone()) {
        Ok(data) => Some(data),
        Err(err) => panic!("Malformed semantic tokens response ({}): {}", err, message),
    }
}

fn find_rust_analyzer() -> String {
    // let root = "/Users/jimmyhmiller/.vscode/extensions/";
    // let folder = fs::read_dir(root)
    //     .unwrap()
    //     .map(|res| res.map(|e| e.path()))
    //     .find(|path| {
    //         path.as_ref()
    //             .unwrap()
    //             .file_name()
    //             .unwrap()
    //             .to_str()
    //             .unwrap()
    //             .starts_with("rust-lang.rust-analyzer")
    //     })
    //     .unwrap()
    //     .unwrap();

    // format!("{}/server/rust-analyzer", folder.to_str().unwrap())
    // "/Users/jimmyhmiller/.vscode/extensions/rust-lang.rust-analyzer-0.3.2228-darwin-arm64/server/rust-analyzer".to_string()
    "/Users/jimmyhmiller/Documents/Code/PlayGround/rust/lsp-inspector/target/debug/client".to_string()
}

/// Parses one LSP base-protocol message (headers, blank line, JSON body)
/// from the front of `buffer`. Returns the message and how many bytes it
/// used, or `Ok(None)` if the message hasn't fully arrived yet.
fn parse_json_rpc_message(
    buffer: &str,
) -> Result<Option<(serde_json::Value, usize)>, ParseError> {
    let Some(header_end) = buffer.find("\r\n\r\n") else {
        return Ok(None);
    };
    let header = &buffer[..header_end];
    let body_start = header_end + 4;
    let content_length = header.split("\r\n").find_map(|line| {
        let (name, value) = line.split_once(':')?;
        if name.trim().eq_ignore_ascii_case("Content-Length") {
            value.trim().parse::<usize>().ok()
        } else {
            None
        }
    });
    let Some(content_length) = content_length else {
        return Err(ParseError::InvalidHeader {
            header: header.to_string(),
            consumed: body_start,
        });
    };
    let body_end = body_start + content_length;
    if buffer.len() < body_end {
        return Ok(None);
    }
    let Some(body) = buffer.get(body_start..body_end) else {
        return Err(ParseError::InvalidHeader {
            header: format!("{} (body does not end on a character boundary)", header),
            consumed: body_start,
        });
    };
    match serde_json::from_str(body) {
        Ok(value) => Ok(Some((value, body_end))),
        Err(err) => Err(ParseError::InvalidJson {
            error: err.to_string(),
            consumed: body_end,
        }),
    }
}

app!(ProcessSpawner);

#[test]
fn parse_rpc() {
    let parse = |s: &str| parse_json_rpc_message(s).unwrap();

    let (value, consumed) = parse("Content-Length: 2\r\n\r\n{}").unwrap();
    assert_eq!(value, json!({}));
    assert_eq!(consumed, 23);

    // Incomplete: body, blank line, or header still arriving.
    assert!(parse("Content-Length: 2\r\n\r\n{").is_none());
    assert!(parse("Content-Length: 2\r\n\r\n").is_none());
    assert!(parse("Content-Length: 2\r\n").is_none());
    assert!(parse("Content-Le").is_none());

    // Two messages back to back.
    let two = "Content-Length: 8\r\n\r\n{\"a\": 1}Content-Length: 8\r\n\r\n{\"b\": 2}";
    let (first, consumed) = parse(two).unwrap();
    assert_eq!(first, json!({"a": 1}));
    let (second, _) = parse(&two[consumed..]).unwrap();
    assert_eq!(second, json!({"b": 2}));

    // Other headers and header case are allowed.
    let (value, _) = parse(
        "content-length: 2\r\nContent-Type: application/vscode-jsonrpc; charset=utf-8\r\n\r\n{}",
    )
    .unwrap();
    assert_eq!(value, json!({}));

    // Content-Length counts bytes, not chars.
    let (value, _) = parse("Content-Length: 13\r\n\r\n{\"a\": \"éé\"}").unwrap();
    assert_eq!(value, json!({"a": "éé"}));

    assert!(matches!(
        parse_json_rpc_message("Content-Length: 3\r\n\r\n{a}"),
        Err(ParseError::InvalidJson { consumed: 24, .. })
    ));
    assert!(matches!(
        parse_json_rpc_message("X: 1\r\n\r\n{}"),
        Err(ParseError::InvalidHeader { consumed: 8, .. })
    ));
}
