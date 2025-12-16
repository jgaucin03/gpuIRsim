/**
 * @file GLRenderer.cpp
 * @brief OpenGL renderer implementation
 */

#include "render/GLRenderer.hpp"

#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>

#include <iostream>
#include <stdexcept>

namespace irsim {

// =============================================================================
// Shader Sources (embedded for simplicity)
// =============================================================================

static const char* VERTEX_SHADER_SOURCE = R"(
#version 330 core

layout(location = 0) in vec2 aPos;
layout(location = 1) in vec2 aTexCoord;

out vec2 TexCoord;

void main() {
    gl_Position = vec4(aPos, 0.0, 1.0);
    TexCoord = aTexCoord;
}
)";

static const char* FRAGMENT_SHADER_SOURCE = R"(
#version 330 core

in vec2 TexCoord;
out vec4 FragColor;

uniform sampler2D uTexture;

void main() {
    FragColor = texture(uTexture, TexCoord);
}
)";

// Fullscreen quad vertices: position (x, y) and texture coordinates (u, v)
static const float QUAD_VERTICES[] = {
    // Position     // TexCoord
    -1.0f, -1.0f,   0.0f, 0.0f,   // Bottom-left
     1.0f, -1.0f,   1.0f, 0.0f,   // Bottom-right
     1.0f,  1.0f,   1.0f, 1.0f,   // Top-right
    
    -1.0f, -1.0f,   0.0f, 0.0f,   // Bottom-left
     1.0f,  1.0f,   1.0f, 1.0f,   // Top-right
    -1.0f,  1.0f,   0.0f, 1.0f    // Top-left
};

// =============================================================================
// GLRenderer Implementation
// =============================================================================

GLRenderer::GLRenderer()
    : m_window(nullptr)
    , m_windowWidth(0)
    , m_windowHeight(0)
    , m_contentScale(1.0f)
    , m_shaderProgram(0)
    , m_textureLoc(-1)
    , m_quadVAO(0)
    , m_quadVBO(0)
    , m_initialized(false)
    , m_lastMouseX(0.0)
    , m_lastMouseY(0.0)
{
}

GLRenderer::~GLRenderer() {
    shutdown();
}

bool GLRenderer::initialize(int windowWidth, int windowHeight, 
                            const std::string& title) {
    if (m_initialized) {
        return true;
    }
    
    // Initialize GLFW
    if (!initGLFW(windowWidth, windowHeight, title)) {
        std::cerr << "Failed to initialize GLFW" << std::endl;
        return false;
    }
    
    // Initialize GLEW
    if (!initGLEW()) {
        std::cerr << "Failed to initialize GLEW" << std::endl;
        return false;
    }
    
    // Initialize shaders
    if (!initShaders()) {
        std::cerr << "Failed to initialize shaders" << std::endl;
        return false;
    }
    
    // Initialize fullscreen quad
    initQuad();
    
    // Initialize ImGui
    if (!initImGui()) {
        std::cerr << "Failed to initialize ImGui" << std::endl;
        return false;
    }
    
    // Set OpenGL state
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_CULL_FACE);
    
    m_initialized = true;
    
    std::cout << "OpenGL Renderer initialized successfully" << std::endl;
    std::cout << "  OpenGL Version: " << glGetString(GL_VERSION) << std::endl;
    std::cout << "  GLSL Version: " << glGetString(GL_SHADING_LANGUAGE_VERSION) << std::endl;
    std::cout << "  Renderer: " << glGetString(GL_RENDERER) << std::endl;
    
    return true;
}

void GLRenderer::shutdown() {
    if (!m_initialized) return;
    
    cleanupImGui();
    cleanupQuad();
    cleanupShaders();
    
    if (m_window) {
        glfwDestroyWindow(m_window);
        m_window = nullptr;
    }
    
    glfwTerminate();
    
    m_initialized = false;
}

bool GLRenderer::initGLFW(int width, int height, const std::string& title) {
    if (!glfwInit()) {
        return false;
    }
    
    // Request OpenGL 3.3 Core Profile
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    
#ifdef __APPLE__
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE);
#endif
    
    // Window hints
    glfwWindowHint(GLFW_RESIZABLE, GLFW_TRUE);
    glfwWindowHint(GLFW_DOUBLEBUFFER, GLFW_TRUE);
    
    // Create window
    m_window = glfwCreateWindow(width, height, title.c_str(), nullptr, nullptr);
    if (!m_window) {
        glfwTerminate();
        return false;
    }
    
    glfwMakeContextCurrent(m_window);
    
    // Enable VSync
    glfwSwapInterval(1);
    
    // Get framebuffer size (may differ from window size on HiDPI)
    glfwGetFramebufferSize(m_window, &m_windowWidth, &m_windowHeight);
    
    // Get content scale for HiDPI
    float xscale, yscale;
    glfwGetWindowContentScale(m_window, &xscale, &yscale);
    m_contentScale = xscale;  // Assume uniform scaling
    
    // Set user pointer for callbacks
    glfwSetWindowUserPointer(m_window, this);
    
    // Set callbacks
    glfwSetKeyCallback(m_window, keyCallbackStatic);
    glfwSetFramebufferSizeCallback(m_window, resizeCallbackStatic);
    glfwSetMouseButtonCallback(m_window, mouseButtonCallbackStatic);
    glfwSetCursorPosCallback(m_window, cursorPosCallbackStatic);
    
    return true;
}

bool GLRenderer::initGLEW() {
    glewExperimental = GL_TRUE;
    GLenum err = glewInit();
    if (err != GLEW_OK) {
        std::cerr << "GLEW Error: " << glewGetErrorString(err) << std::endl;
        return false;
    }
    
    // Clear any OpenGL errors generated by GLEW
    while (glGetError() != GL_NO_ERROR) {}
    
    return true;
}

bool GLRenderer::initShaders() {
    // Compile vertex shader
    GLuint vertexShader = compileShader(GL_VERTEX_SHADER, VERTEX_SHADER_SOURCE);
    if (vertexShader == 0) {
        return false;
    }
    
    // Compile fragment shader
    GLuint fragmentShader = compileShader(GL_FRAGMENT_SHADER, FRAGMENT_SHADER_SOURCE);
    if (fragmentShader == 0) {
        glDeleteShader(vertexShader);
        return false;
    }
    
    // Link program
    m_shaderProgram = linkProgram(vertexShader, fragmentShader);
    
    // Shaders can be deleted after linking
    glDeleteShader(vertexShader);
    glDeleteShader(fragmentShader);
    
    if (m_shaderProgram == 0) {
        return false;
    }
    
    // Get uniform locations
    m_textureLoc = glGetUniformLocation(m_shaderProgram, "uTexture");
    
    return true;
}

bool GLRenderer::initImGui() {
    // Setup Dear ImGui context
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    
    // Scale fonts for HiDPI
    io.FontGlobalScale = m_contentScale;
    
    // Setup style
    ImGui::StyleColorsDark();
    ImGuiStyle& style = ImGui::GetStyle();
    style.ScaleAllSizes(m_contentScale);
    
    // Customize style for a modern look
    style.WindowRounding = 8.0f;
    style.FrameRounding = 4.0f;
    style.GrabRounding = 4.0f;
    style.PopupRounding = 4.0f;
    style.ScrollbarRounding = 4.0f;
    
    // Color scheme - subtle blue accent
    ImVec4* colors = style.Colors;
    colors[ImGuiCol_WindowBg] = ImVec4(0.08f, 0.08f, 0.10f, 0.95f);
    colors[ImGuiCol_TitleBg] = ImVec4(0.12f, 0.12f, 0.14f, 1.0f);
    colors[ImGuiCol_TitleBgActive] = ImVec4(0.16f, 0.16f, 0.20f, 1.0f);
    colors[ImGuiCol_FrameBg] = ImVec4(0.15f, 0.15f, 0.18f, 1.0f);
    colors[ImGuiCol_FrameBgHovered] = ImVec4(0.20f, 0.20f, 0.24f, 1.0f);
    colors[ImGuiCol_FrameBgActive] = ImVec4(0.25f, 0.25f, 0.30f, 1.0f);
    colors[ImGuiCol_Button] = ImVec4(0.20f, 0.35f, 0.55f, 1.0f);
    colors[ImGuiCol_ButtonHovered] = ImVec4(0.25f, 0.45f, 0.65f, 1.0f);
    colors[ImGuiCol_ButtonActive] = ImVec4(0.30f, 0.50f, 0.70f, 1.0f);
    colors[ImGuiCol_SliderGrab] = ImVec4(0.30f, 0.50f, 0.70f, 1.0f);
    colors[ImGuiCol_SliderGrabActive] = ImVec4(0.40f, 0.60f, 0.80f, 1.0f);
    colors[ImGuiCol_Header] = ImVec4(0.20f, 0.35f, 0.55f, 0.8f);
    colors[ImGuiCol_HeaderHovered] = ImVec4(0.25f, 0.45f, 0.65f, 1.0f);
    colors[ImGuiCol_HeaderActive] = ImVec4(0.30f, 0.50f, 0.70f, 1.0f);
    
    // Setup Platform/Renderer backends
    ImGui_ImplGlfw_InitForOpenGL(m_window, true);
    ImGui_ImplOpenGL3_Init("#version 330");
    
    return true;
}

void GLRenderer::initQuad() {
    // Create VAO
    glGenVertexArrays(1, &m_quadVAO);
    glBindVertexArray(m_quadVAO);
    
    // Create VBO
    glGenBuffers(1, &m_quadVBO);
    glBindBuffer(GL_ARRAY_BUFFER, m_quadVBO);
    glBufferData(GL_ARRAY_BUFFER, sizeof(QUAD_VERTICES), QUAD_VERTICES, GL_STATIC_DRAW);
    
    // Position attribute (location 0)
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void*)0);
    glEnableVertexAttribArray(0);
    
    // Texture coordinate attribute (location 1)
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), 
                          (void*)(2 * sizeof(float)));
    glEnableVertexAttribArray(1);
    
    // Unbind
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    glBindVertexArray(0);
}

void GLRenderer::cleanupShaders() {
    if (m_shaderProgram) {
        glDeleteProgram(m_shaderProgram);
        m_shaderProgram = 0;
    }
}

void GLRenderer::cleanupQuad() {
    if (m_quadVBO) {
        glDeleteBuffers(1, &m_quadVBO);
        m_quadVBO = 0;
    }
    if (m_quadVAO) {
        glDeleteVertexArrays(1, &m_quadVAO);
        m_quadVAO = 0;
    }
}

void GLRenderer::cleanupImGui() {
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
}

GLuint GLRenderer::compileShader(GLenum type, const char* source) {
    GLuint shader = glCreateShader(type);
    glShaderSource(shader, 1, &source, nullptr);
    glCompileShader(shader);
    
    // Check for errors
    GLint success;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &success);
    if (!success) {
        char infoLog[512];
        glGetShaderInfoLog(shader, sizeof(infoLog), nullptr, infoLog);
        std::cerr << "Shader compilation error: " << infoLog << std::endl;
        glDeleteShader(shader);
        return 0;
    }
    
    return shader;
}

GLuint GLRenderer::linkProgram(GLuint vertexShader, GLuint fragmentShader) {
    GLuint program = glCreateProgram();
    glAttachShader(program, vertexShader);
    glAttachShader(program, fragmentShader);
    glLinkProgram(program);
    
    // Check for errors
    GLint success;
    glGetProgramiv(program, GL_LINK_STATUS, &success);
    if (!success) {
        char infoLog[512];
        glGetProgramInfoLog(program, sizeof(infoLog), nullptr, infoLog);
        std::cerr << "Shader linking error: " << infoLog << std::endl;
        glDeleteProgram(program);
        return 0;
    }
    
    return program;
}

bool GLRenderer::shouldClose() const {
    return m_window && glfwWindowShouldClose(m_window);
}

void GLRenderer::beginFrame() {
    glfwPollEvents();
    
    // Update framebuffer size
    glfwGetFramebufferSize(m_window, &m_windowWidth, &m_windowHeight);
    glViewport(0, 0, m_windowWidth, m_windowHeight);
    
    // Clear framebuffer
    glClearColor(0.1f, 0.1f, 0.12f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
}

void GLRenderer::endFrame() {
    glfwSwapBuffers(m_window);
}

GLuint GLRenderer::createTexture(int width, int height) {
    GLuint textureId;
    glGenTextures(1, &textureId);
    glBindTexture(GL_TEXTURE_2D, textureId);
    
    // Set texture parameters
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    
    // Allocate texture storage
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, width, height, 0, 
                 GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    
    glBindTexture(GL_TEXTURE_2D, 0);
    
    return textureId;
}

void GLRenderer::deleteTexture(GLuint textureId) {
    if (textureId) {
        glDeleteTextures(1, &textureId);
    }
}

void GLRenderer::updateTexture(GLuint textureId, int width, int height,
                               const unsigned char* data) {
    glBindTexture(GL_TEXTURE_2D, textureId);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, width, height,
                    GL_RGBA, GL_UNSIGNED_BYTE, data);
    glBindTexture(GL_TEXTURE_2D, 0);
}

void GLRenderer::renderTexture(GLuint textureId) {
    glUseProgram(m_shaderProgram);
    
    // Bind texture
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, textureId);
    glUniform1i(m_textureLoc, 0);
    
    // Draw fullscreen quad
    glBindVertexArray(m_quadVAO);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glBindVertexArray(0);
    
    glBindTexture(GL_TEXTURE_2D, 0);
    glUseProgram(0);
}

void GLRenderer::beginImGui() {
    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();
}

void GLRenderer::endImGui() {
    ImGui::Render();
    ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
}

// =============================================================================
// GLFW Callbacks
// =============================================================================

void GLRenderer::keyCallbackStatic(GLFWwindow* window, int key, int /*scancode*/,
                                    int action, int /*mods*/) {
    auto* renderer = static_cast<GLRenderer*>(glfwGetWindowUserPointer(window));
    if (renderer && renderer->m_keyCallback) {
        renderer->m_keyCallback(key, action);
    }
}

void GLRenderer::resizeCallbackStatic(GLFWwindow* window, int width, int height) {
    auto* renderer = static_cast<GLRenderer*>(glfwGetWindowUserPointer(window));
    if (renderer) {
        renderer->m_windowWidth = width;
        renderer->m_windowHeight = height;
        if (renderer->m_resizeCallback) {
            renderer->m_resizeCallback(width, height);
        }
    }
}

void GLRenderer::mouseButtonCallbackStatic(GLFWwindow* window, int button,
                                            int action, int /*mods*/) {
    auto* renderer = static_cast<GLRenderer*>(glfwGetWindowUserPointer(window));
    if (renderer && renderer->m_mouseCallback) {
        renderer->m_mouseCallback(renderer->m_lastMouseX, renderer->m_lastMouseY, 
                                   button, action);
    }
}

void GLRenderer::cursorPosCallbackStatic(GLFWwindow* window, double x, double y) {
    auto* renderer = static_cast<GLRenderer*>(glfwGetWindowUserPointer(window));
    if (renderer) {
        renderer->m_lastMouseX = x;
        renderer->m_lastMouseY = y;
    }
}

} // namespace irsim


