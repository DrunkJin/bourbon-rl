//! Interactive window: runs a task in real time with a trained or idle policy.

use crate::render::{open_device, Camera, Renderer};
use learn::env::{End, Env};
use learn::nn::Tape;
use learn::policy::Policy;
use learn::rng::Rng;
use std::sync::Arc;
use std::time::{Duration, Instant};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

/// An environment driven by a policy, or by zero actions without one.
pub struct Player {
    pub env: Box<dyn Env>,
    policy: Option<Policy>,
    rng: Rng,
    obs: Vec<f32>,
    act: Vec<f32>,
    tape: Tape,
}

impl Player {
    pub fn new(mut env: Box<dyn Env>, policy: Option<Policy>, seed: u64) -> Player {
        let mut rng = Rng::new(seed);
        env.reset(&mut rng);
        let (obs, act) = (vec![0.0; env.obs_dim()], vec![0.0; env.act_dim()]);
        Player { env, policy, rng, obs, act, tape: Tape::default() }
    }
    pub fn reset(&mut self) {
        self.env.reset(&mut self.rng);
    }
    /// One control step. Returns true when the episode ended and was reset.
    pub fn step(&mut self) -> bool {
        if let Some(p) = &self.policy {
            self.env.observe(&mut self.obs);
            p.act(&self.obs, &mut self.tape, &mut self.act);
        }
        let ended = self.env.step(&self.act, &mut self.rng).end != End::No;
        if ended {
            self.reset();
        }
        ended
    }
    pub fn camera(&self) -> Camera {
        Camera { target: self.env.focus(), yaw: -1.0, pitch: 0.35, distance: self.view_distance() }
    }
    fn view_distance(&self) -> f64 {
        // The cart rail is 5 m long; the other tasks fit a closer view.
        if self.env.act_dim() == 1 { 5.0 } else { 2.8 }
    }
}

struct Screen {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    renderer: Renderer,
}

struct App {
    name: String,
    player: Player,
    camera: Camera,
    screen: Option<Screen>,
    paused: bool,
    speed: f64,
    dragging: bool,
    cursor: (f64, f64),
    last: Instant,
    owed: f64,
    titled: Instant,
    error: Option<String>,
}

pub fn run(name: &str, player: Player) -> Result<(), String> {
    let events = EventLoop::new().map_err(|e| format!("cannot open a window: {e}"))?;
    let camera = player.camera();
    let now = Instant::now();
    let mut app = App {
        name: name.to_string(),
        player,
        camera,
        screen: None,
        paused: false,
        speed: 1.0,
        dragging: false,
        cursor: (0.0, 0.0),
        last: now,
        owed: 0.0,
        titled: now - Duration::from_secs(1),
        error: None,
    };
    events.run_app(&mut app).map_err(|e| e.to_string())?;
    app.error.map_or(Ok(()), Err)
}

impl App {
    fn open(&mut self, events: &ActiveEventLoop) -> Result<Screen, String> {
        let attributes = Window::default_attributes()
            .with_title("bourbon")
            .with_inner_size(LogicalSize::new(1100.0, 720.0));
        let window = Arc::new(events.create_window(attributes).map_err(|e| e.to_string())?);
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let surface = instance.create_surface(window.clone()).map_err(|e| e.to_string())?;
        let (adapter, device, queue) = open_device(&instance, Some(&surface))?;
        let size = window.inner_size();
        let mut config = surface
            .get_default_config(&adapter, size.width.max(1), size.height.max(1))
            .ok_or("the GPU cannot draw to this window")?;
        let formats = surface.get_capabilities(&adapter).formats;
        config.format = formats.iter().copied().find(|f| *f != f.remove_srgb_suffix()).unwrap_or(config.format);
        config.present_mode = wgpu::PresentMode::AutoVsync;
        surface.configure(&device, &config);
        let renderer = Renderer::new(device, queue, config.format);
        Ok(Screen { window, surface, config, renderer })
    }

    fn advance(&mut self) {
        let now = Instant::now();
        let elapsed = (now - self.last).as_secs_f64();
        self.last = now;
        if !self.paused {
            // Cap the backlog so a hidden window does not fast-forward.
            self.owed = (self.owed + elapsed * self.speed).min(0.1 * self.speed.max(1.0));
            let dt = self.player.env.control_dt();
            while self.owed >= dt {
                self.player.step();
                self.owed -= dt;
            }
        }
        let blend = 1.0 - (-8.0 * elapsed).exp();
        let focus = self.player.env.focus();
        self.camera.target += (focus - self.camera.target) * blend;
        if !((focus - self.camera.target).norm() < 3.0) {
            self.camera.target = focus;
        }
    }

    fn draw(&mut self) {
        self.advance();
        let Some(screen) = &mut self.screen else { return };
        if self.titled.elapsed() > Duration::from_millis(200) {
            self.titled = Instant::now();
            let (label, value) = self.player.env.metric();
            let state = if self.paused { "paused".into() } else { format!("{}x", self.speed) };
            screen.window.set_title(&format!(
                "bourbon: {} | {label} {value:.3} | {state} | Space pause, R reset, [ ] speed",
                self.name
            ));
        }
        use wgpu::CurrentSurfaceTexture as Frame;
        match screen.surface.get_current_texture() {
            Frame::Success(frame) | Frame::Suboptimal(frame) => {
                let view = frame.texture.create_view(&Default::default());
                let size = (screen.config.width, screen.config.height);
                let env = &self.player.env;
                screen.renderer.draw(&view, size, &self.camera, env.sim(), env.goal());
                screen.renderer.queue().present(frame);
            }
            Frame::Outdated | Frame::Lost => {
                screen.surface.configure(screen.renderer.device(), &screen.config);
            }
            // Hidden window: avoid a busy loop.
            _ => std::thread::sleep(Duration::from_millis(30)),
        }
        screen.window.request_redraw();
    }

    fn key(&mut self, code: KeyCode, events: &ActiveEventLoop) {
        match code {
            KeyCode::Space => self.paused = !self.paused,
            KeyCode::KeyR => self.player.reset(),
            KeyCode::BracketLeft => self.speed = (self.speed * 0.5).max(0.125),
            KeyCode::BracketRight => self.speed = (self.speed * 2.0).min(8.0),
            KeyCode::Escape => events.exit(),
            _ => {}
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, events: &ActiveEventLoop) {
        events.set_control_flow(ControlFlow::Wait);
        if self.screen.is_some() {
            return;
        }
        match self.open(events) {
            Ok(screen) => {
                screen.window.request_redraw();
                self.screen = Some(screen);
                self.last = Instant::now();
            }
            Err(e) => {
                self.error = Some(e);
                events.exit();
            }
        }
    }

    fn window_event(&mut self, events: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => events.exit(),
            WindowEvent::RedrawRequested => self.draw(),
            WindowEvent::Resized(size) if size.width > 0 && size.height > 0 => {
                if let Some(s) = &mut self.screen {
                    s.config.width = size.width;
                    s.config.height = size.height;
                    s.surface.configure(s.renderer.device(), &s.config);
                }
            }
            WindowEvent::KeyboardInput { event, .. }
                if event.state == ElementState::Pressed && !event.repeat =>
            {
                if let PhysicalKey::Code(code) = event.physical_key {
                    self.key(code, events);
                }
            }
            WindowEvent::MouseInput { state, button: MouseButton::Left, .. } => {
                self.dragging = state == ElementState::Pressed;
            }
            WindowEvent::CursorMoved { position: p, .. } => {
                if self.dragging {
                    self.camera.yaw -= (p.x - self.cursor.0) * 0.004;
                    self.camera.pitch =
                        (self.camera.pitch + (p.y - self.cursor.1) * 0.004).clamp(-0.1, 1.5);
                }
                self.cursor = (p.x, p.y);
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let amount = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y as f64 * 0.1,
                    MouseScrollDelta::PixelDelta(p) => p.y * 0.003,
                };
                self.camera.distance = (self.camera.distance * (-amount).exp()).clamp(0.4, 30.0);
            }
            _ => {}
        }
    }
}
